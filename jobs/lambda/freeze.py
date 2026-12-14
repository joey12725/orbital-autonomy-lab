"""Write and verify the frozen manifest for one rented training job. Standard library only.

    python3 jobs/lambda/freeze.py write --config C --data D --out M [--rehearsal]
    python3 jobs/lambda/freeze.py verify --manifest M [--config C --data D]
        [--on-instance --root R] [--rehearsal]

The manifest pins everything the job depends on: the git revision (and that
the tree is clean), the lockfiles, the training config (file and canonical
hashes, and whether the model is pinned), the dataset (dataset, split, report
and per-file hashes) and a hash over the job code itself. `verify` recomputes
each one and fails on any difference. On the instance there is no git
checkout; the shipped tree carries a REVISION file written by launch.sh from
`git archive`, and the code hash stands in for the git status check.

The config is checked with the trainer's own rules (`oal.qwen.config.validate`,
standard library only, loaded from this tree): for a real manifest with
`for_launch=True`, so the model revision must be a 40-character commit hash
and not a branch or tag, and for a rehearsal with `for_launch=False`. A
config the trainer would refuse is refused here, before any instance exists.

A manifest written with `--rehearsal` may come from a dirty tree and an
unpinned config. Preflight refuses it for a real launch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "oal.lambda.freeze/1"
LOCKFILES = ("python/uv.lock", "Cargo.lock", "jobs/lambda/requirements-gpu.txt")
CODE_ROOTS = ("python/oal/qwen", "python/oal/__init__.py", "python/pyproject.toml", "jobs/lambda")
CODE_EXCLUDE_PARTS = {"__pycache__", "frozen", "runs", ".pytest_cache"}
CODE_EXCLUDE_NAMES = {"rental.json", "controls.json"}
CODE_SUFFIXES = (".py", ".sh", ".json", ".txt", ".toml", ".md")
TODO_MARK = "TODO-PIN"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")  # same rule as oal.qwen.config


class FreezeError(RuntimeError):
    pass


def config_problems(cfg: dict, *, for_launch: bool) -> list[str]:
    """The trainer's validation of a training config. Empty means valid."""
    python_root = str(REPO / "python")
    if python_root not in sys.path:
        sys.path.insert(0, python_root)
    from oal.qwen import config as qconfig  # standard library only; no torch

    if not isinstance(cfg, dict):
        return ["config is not a JSON object"]
    return qconfig.validate(cfg, for_launch=for_launch)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha256(obj) -> str:
    """Same canonical form as oal.qwen.canonical."""
    data = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
    )
    if out.returncode != 0:
        raise FreezeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def git_state() -> dict:
    dirty = [ln[3:] for ln in _git("status", "--porcelain").splitlines() if ln.strip()]
    return {
        "revision": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(dirty),
        "dirty_paths": dirty,
    }


def code_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for rel in CODE_ROOTS:
        p = root / rel
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                parts = set(f.relative_to(root).parts)
                keep = f.suffix in CODE_SUFFIXES or f.name == ".gitignore"
                excluded = parts & CODE_EXCLUDE_PARTS or f.name in CODE_EXCLUDE_NAMES
                if f.is_file() and keep and not excluded:
                    files.append(f)
    return sorted(files)


def code_hash(root: Path) -> dict:
    entries = [[str(f.relative_to(root)), file_sha256(f)] for f in code_files(root)]
    return {"sha256": canonical_sha256(entries), "files": len(entries)}


def lockfile_hashes(root: Path) -> dict:
    out = {}
    for rel in LOCKFILES:
        p = root / rel
        if not p.is_file():
            raise FreezeError(f"lockfile missing: {rel}")
        out[rel] = file_sha256(p)
    return out


def config_entry(path: Path, root: Path) -> dict:
    cfg = json.loads(path.read_text())
    model = cfg.get("model", {}) if isinstance(cfg, dict) else {}
    model = model if isinstance(model, dict) else {}
    pinned = (
        all(
            isinstance(model.get(k), str) and model.get(k) and TODO_MARK not in model[k]
            for k in ("id", "revision")
        )
        and isinstance(model.get("revision"), str)
        and bool(REVISION_RE.match(model["revision"]))
    )
    return {
        "path": _rel(path, root),
        "sha256": file_sha256(path),
        "canonical_sha256": canonical_sha256(cfg),
        "name": cfg.get("name"),
        "model_id": model.get("id"),
        "model_revision": model.get("revision"),
        "pinned": pinned,
    }


def dataset_entry(data: Path, root: Path) -> dict:
    report_path = data / "report.json"
    if not report_path.is_file():
        raise FreezeError(f"{data} has no report.json; build the dataset first")
    report = json.loads(report_path.read_text())
    for name, digest in report["files"].items():
        if file_sha256(data / name) != digest:
            raise FreezeError(f"{data / name} does not match its dataset report")
    return {
        "path": _rel(data, root),
        "report_sha256": file_sha256(report_path),
        "dataset_sha256": report["dataset_sha256"],
        "split_sha256": report["split_sha256"],
        "files": report["files"],
        "rows": {k: v["rows"] for k, v in report["statistics"]["splits"].items()},
    }


def _rel(path: Path, root: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(root.resolve()))
    except ValueError:
        return str(path)


def write(config: Path, data: Path, out: Path, *, rehearsal: bool) -> dict:
    git = git_state()
    if git["dirty"] and not rehearsal:
        raise FreezeError(
            "working tree is dirty; commit first (or use --rehearsal for a mock run):\n  "
            + "\n  ".join(git["dirty_paths"][:20])
        )
    cfg = config_entry(config, REPO)
    if not cfg["pinned"] and not rehearsal:
        raise FreezeError(
            f"{config}: model id and revision must be pinned ({TODO_MARK} replaced, revision "
            "a 40-character commit hash, not a branch or tag)"
        )
    errors = config_problems(json.loads(config.read_text()), for_launch=not rehearsal)
    if errors:
        raise FreezeError(f"{config} fails the trainer's validation:\n  " + "\n  ".join(errors))
    manifest = {
        "schema": SCHEMA,
        "created_unix": round(time.time(), 3),
        "rehearsal": rehearsal,
        "git": git,
        "lockfiles": lockfile_hashes(REPO),
        "config": cfg,
        "dataset": dataset_entry(data, REPO),
        "code": code_hash(REPO),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify(
    manifest_path: Path,
    *,
    root: Path = REPO,
    config: Path | None = None,
    data: Path | None = None,
    on_instance: bool = False,
    allow_rehearsal: bool = False,
) -> list[str]:
    """Return every difference between the manifest and what is on disk."""
    m = json.loads(manifest_path.read_text())
    problems: list[str] = []
    if m.get("schema") != SCHEMA:
        return [f"manifest schema is not {SCHEMA}"]
    if m["rehearsal"] and not allow_rehearsal:
        problems.append("manifest was written for a rehearsal; refuse for a real launch")
    if on_instance:
        rev_file = root / "REVISION"
        rev = rev_file.read_text().strip() if rev_file.is_file() else None
        if rev != m["git"]["revision"]:
            problems.append(f"shipped REVISION {rev} != manifest {m['git']['revision']}")
    else:
        git = git_state()
        if git["revision"] != m["git"]["revision"]:
            problems.append(f"HEAD {git['revision']} != manifest {m['git']['revision']}")
        if git["dirty"] and not (allow_rehearsal and m["rehearsal"]):
            problems.append("working tree is dirty")
    try:
        locks = lockfile_hashes(root)
        for rel, digest in m["lockfiles"].items():
            if locks.get(rel) != digest:
                problems.append(f"lockfile {rel} changed")
    except FreezeError as exc:
        problems.append(str(exc))
    if code_hash(root)["sha256"] != m["code"]["sha256"]:
        problems.append("job code differs from the frozen code hash")
    cfg_path = config or root / m["config"]["path"]
    try:
        cfg = config_entry(cfg_path, root)
        for key in ("sha256", "canonical_sha256"):
            if cfg[key] != m["config"][key]:
                problems.append(f"config {key} differs")
        rehearsal_ok = allow_rehearsal and m["rehearsal"]
        if not cfg["pinned"] and not rehearsal_ok:
            problems.append(f"config model fields still {TODO_MARK} or revision not a commit hash")
        for err in config_problems(json.loads(cfg_path.read_text()), for_launch=not rehearsal_ok):
            problems.append(f"config: {err}")
    except (OSError, ValueError) as exc:
        problems.append(f"config unreadable: {exc}")
    data_path = data or root / m["dataset"]["path"]
    try:
        ds = dataset_entry(data_path, root)
        for key in ("report_sha256", "dataset_sha256", "split_sha256", "files"):
            if ds[key] != m["dataset"][key]:
                problems.append(f"dataset {key} differs")
    except (OSError, ValueError, FreezeError) as exc:
        problems.append(f"dataset: {exc}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write or verify the frozen job manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--config", required=True)
    w.add_argument("--data", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--rehearsal", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--config", default=None)
    v.add_argument("--data", default=None)
    v.add_argument("--root", default=str(REPO))
    v.add_argument("--on-instance", action="store_true")
    v.add_argument("--rehearsal", action="store_true", help="accept a rehearsal manifest")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "write":
            m = write(Path(args.config), Path(args.data), Path(args.out), rehearsal=args.rehearsal)
            print(json.dumps({"written": args.out, "revision": m["git"]["revision"],
                              "config": m["config"]["canonical_sha256"],
                              "dataset": m["dataset"]["dataset_sha256"],
                              "split": m["dataset"]["split_sha256"],
                              "rehearsal": m["rehearsal"]}, indent=2))  # fmt: skip
            return 0
        problems = verify(
            Path(args.manifest),
            root=Path(args.root),
            config=Path(args.config) if args.config else None,
            data=Path(args.data) if args.data else None,
            on_instance=args.on_instance,
            allow_rehearsal=args.rehearsal,
        )
    except FreezeError as exc:
        print(f"freeze: {exc}", file=sys.stderr)
        return 1
    if problems:
        print("freeze verify FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("freeze verify OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
