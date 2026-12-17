"""Write and verify the frozen manifest for one rented training job. Standard library only.

    python3 jobs/lambda/freeze.py write --config C --data D --out M [--rehearsal]
    python3 jobs/lambda/freeze.py verify --manifest M [--config C --data D]
        [--on-instance --root R] [--rehearsal]

The manifest pins everything the job depends on: the git revision (and that
the tree is clean), the lockfiles, the training config (file and canonical
hashes, and whether the model is pinned), the dataset (dataset, split, report
and per-file hashes), Experiment F's freeze record for that dataset and a hash
over the job code itself. `verify` recomputes each one and fails on any
difference. On the instance there is no git checkout; the shipped tree carries
a REVISION file written by launch.sh from `git archive`, and the code hash
stands in for the git status check.

The training corpus is Experiment F's frozen corpus: the dataset directory is
its rental bundle `RUN/exports/qwen` (train and development splits only) and
its freeze record `RUN/freeze.json` (or the record named by `write
--f-freeze`). A real manifest needs that record (schema oal.f.freeze/3) to say
profile production, tier full, status frozen, a clean tree, all ten leakage
checks passed, every integrity check and quota met, every rental condition
true, the corpus gates passed and a sealed commitment, with the bundle's
dataset, split and file hashes equal to the dataset's (ruling: "Require
production status, all ten checks, matching build and hashes ... A successful
reassembly of a development manifest cannot pass"). A dataset directory that
holds any test or held-out file is refused outright, rehearsal or not
(docs/amendments-before-freeze.md, ruling A): nothing that ships to a GPU host
may hold a sealed split. `write` refuses anything else; `verify` re-reads the
record, checks its hash against the manifest and applies the same rules; on the instance it
applies them to the summary the manifest recorded. The record's own `rental`
decision stays `no-go` until the GPU host clears its `unverified` items, so it
is recorded, not required.

The config is checked with the trainer's own rules (`oal.qwen.config.validate`,
standard library only, loaded from this tree): for a real manifest with
`for_launch=True`, so the model revision must be a 40-character commit hash
and not a branch or tag, and for a rehearsal with `for_launch=False`. A
config the trainer would refuse is refused here, before any instance exists.

A manifest written with `--rehearsal` may come from a dirty tree, an unpinned
config and a development corpus (or one with no F freeze record); it records
what the corpus is and stays a rehearsal. Preflight and launch.sh refuse it for
a real launch.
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
SCHEMA = "oal.lambda.freeze/2"
# Experiment F's freeze record (oal.program.f_audit.FREEZE_SCHEMA; a test pins the two together,
# as this module is standard library only and cannot import it).
F_FREEZE_SCHEMA = "oal.f.freeze/3"
# Splits no rental bundle may hold (file names and report entries starting with them).
SEALED_SPLITS = ("test", "holdout")
# The machine-checked rental conditions f_audit.rental_conditions writes; each must be true.
F_RENTAL_CONDITIONS = (
    "production_status_frozen",
    "all_ten_leakage_checks_pass",
    "regeneration_1pct_passed",
    "stochastic_probe_passed",
    "double_assembly_identical",
    "corpus_gates_pass",
)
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


def sealed_split_files(data: Path, report: dict | None = None) -> list[str]:
    """Every file under `data`, file named by its report, or report split that holds a test
    or held-out split. Empty means the directory may ship."""
    names = {p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()}
    if isinstance(report, dict):
        names |= set(report.get("files") or {})
        splits = (report.get("statistics") or {}).get("splits")
        names |= set(splits or {}) if isinstance(splits, dict) else set()
    return sorted(n for n in names if Path(n).name.startswith(SEALED_SPLITS))


def dataset_entry(data: Path, root: Path) -> dict:
    report_path = data / "report.json"
    if not report_path.is_file():
        raise FreezeError(f"{data} has no report.json; build the dataset first")
    report = json.loads(report_path.read_text())
    sealed = sealed_split_files(data, report)
    if sealed:
        raise FreezeError(
            f"{data} holds sealed splits ({', '.join(sealed[:5])}); a rental bundle holds the "
            "train and dev splits only (Experiment F's RUN/exports/qwen)"
        )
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


def default_f_freeze(data: Path) -> Path:
    """Where Experiment F keeps the freeze record of its rental bundle:
    RUN/exports/qwen -> RUN/freeze.json."""
    return data.resolve().parent.parent / "freeze.json"


def f_freeze_summary(record: dict) -> dict:
    """The fields of an F freeze record a launch depends on."""
    rental = record.get("rental") or {}
    bundle = (record.get("exports") or {}).get("qwen") or {}
    git = record.get("git") or {}
    checks = record.get("checks") or {}
    leakage = checks.get("leakage") if isinstance(checks.get("leakage"), dict) else {}
    integrity = checks.get("integrity") if isinstance(checks.get("integrity"), dict) else {}
    sealed = record.get("sealed") or {}
    return {
        "schema": record.get("schema"),
        "profile": record.get("profile"),
        "tier": record.get("tier"),
        "status": record.get("status"),
        "git_revision": git.get("revision"),
        "git_clean": git.get("clean"),
        "rental_conditions": rental.get("conditions"),
        "corpus_gates_pass": (rental.get("corpus_gates") or {}).get("pass"),
        "rental_decision": rental.get("decision"),
        "rental_unverified": rental.get("unverified"),
        "leakage_checks_passed": sorted(
            k for k, v in leakage.items() if isinstance(v, dict) and v.get("status") == "pass"
        ),
        "integrity": integrity,
        "quotas_met": (record.get("quotas_met") or {}).get("all"),
        "sealed_commitment": sealed.get("commitment"),
        "dataset_sha256": bundle.get("dataset_sha256"),
        "split_sha256": bundle.get("split_sha256"),
        "qwen_files": bundle.get("files"),
    }


def f_freeze_problems(summary: dict | None, dataset: dict) -> list[str]:
    """Why this F freeze record cannot back a rental of this dataset. Empty means it can."""
    if not isinstance(summary, dict):
        missing = "no Experiment F freeze record for this dataset"
        return [f"{missing} (a rental trains only on F's frozen production corpus)"]
    problems = []
    if summary.get("schema") != F_FREEZE_SCHEMA:
        problems.append(f"F freeze schema {summary.get('schema')!r} is not {F_FREEZE_SCHEMA}")
    for key, want in (("profile", "production"), ("tier", "full"), ("status", "frozen")):
        if summary.get(key) != want:
            problems.append(f"F freeze {key} is {summary.get(key)!r}, not {want!r}")
    if summary.get("git_clean") is not True:
        problems.append("F freeze was not taken from a clean tree")
    conds = summary.get("rental_conditions")
    conds = conds if isinstance(conds, dict) else {}
    unmet = [k for k in F_RENTAL_CONDITIONS if conds.get(k) is not True]
    unmet += sorted(k for k, v in conds.items() if k not in F_RENTAL_CONDITIONS and v is not True)
    if unmet:
        problems.append(f"F freeze rental conditions not true: {', '.join(unmet)}")
    if summary.get("corpus_gates_pass") is not True:
        problems.append("F freeze corpus gates did not pass")
    if summary.get("leakage_checks_passed") != sorted(str(i) for i in range(1, 11)):
        problems.append("F freeze does not record all ten leakage checks passed")
    integrity = summary.get("integrity") if isinstance(summary.get("integrity"), dict) else {}
    if not integrity or not all(v is True for v in integrity.values()):
        problems.append("F freeze integrity checks did not all pass")
    if summary.get("quotas_met") is not True:
        problems.append("F freeze quotas not met")
    if not re.fullmatch(r"[0-9a-f]{64}", str(summary.get("sealed_commitment") or "")):
        problems.append("F freeze records no sealed commitment")
    for key, ds_key in (
        ("dataset_sha256", "dataset_sha256"),
        ("split_sha256", "split_sha256"),
        ("qwen_files", "files"),
    ):
        if summary.get(key) != dataset[ds_key]:
            problems.append(f"F freeze {key} does not match the dataset")
    return problems


def f_freeze_entry(path: Path | None, dataset: dict, root: Path) -> dict:
    """The manifest's record of the dataset's F freeze: where, its hash, its summary and
    whether it backs a rental."""
    summary, digest, problems = None, None, []
    if path is not None and path.is_file():
        digest = file_sha256(path)
        try:
            record = json.loads(path.read_text())
        except ValueError as exc:
            problems.append(f"F freeze record {path} unreadable: {exc}")
        else:
            if isinstance(record, dict):
                summary = f_freeze_summary(record)
            else:
                problems.append(f"F freeze record {path} is not a JSON object")
    problems = problems or f_freeze_problems(summary, dataset)
    return {
        "path": _rel(path, root) if path is not None else None,
        "sha256": digest,
        "summary": summary,
        "rental_corpus": not problems,
        "problems": problems,
    }


def _rel(path: Path, root: Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(root.resolve()))
    except ValueError:
        return str(path)


def write(
    config: Path, data: Path, out: Path, *, rehearsal: bool, f_freeze: Path | None = None
) -> dict:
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
    dataset = dataset_entry(data, REPO)
    corpus = f_freeze_entry(f_freeze or default_f_freeze(data), dataset, REPO)
    if corpus["problems"] and not rehearsal:
        raise FreezeError(
            f"{data} is not a rental corpus (use --rehearsal for a mock run):\n  "
            + "\n  ".join(corpus["problems"])
        )
    manifest = {
        "schema": SCHEMA,
        "created_unix": round(time.time(), 3),
        "rehearsal": rehearsal,
        "git": git,
        "lockfiles": lockfile_hashes(REPO),
        "config": cfg,
        "dataset": dataset,
        "f_freeze": corpus,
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
    ds = None
    try:
        ds = dataset_entry(data_path, root)
        for key in ("report_sha256", "dataset_sha256", "split_sha256", "files"):
            if ds[key] != m["dataset"][key]:
                problems.append(f"dataset {key} differs")
    except (OSError, ValueError, FreezeError) as exc:
        problems.append(f"dataset: {exc}")
    if not m["rehearsal"]:
        problems += corpus_problems(m, root, ds, on_instance=on_instance)
    return problems


def corpus_problems(m: dict, root: Path, dataset: dict | None, *, on_instance: bool) -> list[str]:
    """A real manifest's dataset must be backed by an F freeze record that allows a rental.
    At the desk the record is re-read (and must be the one the manifest hashed); on the
    instance, where it is not shipped, the rules are applied to the summary the manifest
    recorded."""
    rec = m.get("f_freeze")
    if not isinstance(rec, dict):
        return ["manifest records no Experiment F freeze"]
    dataset = dataset or m["dataset"]
    if on_instance:
        return f_freeze_problems(rec.get("summary"), dataset)
    path = rec.get("path")
    if path is None:
        return f_freeze_problems(None, dataset)
    path = Path(path) if Path(path).is_absolute() else root / path
    try:
        live = f_freeze_entry(path, dataset, root)
    except (OSError, ValueError) as exc:
        return [f"F freeze unreadable: {exc}"]
    problems = list(live["problems"])
    if live["sha256"] != rec.get("sha256"):
        problems.append("F freeze record differs from the one the manifest was written with")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write or verify the frozen job manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--config", required=True)
    w.add_argument("--data", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--rehearsal", action="store_true")
    w.add_argument(
        "--f-freeze",
        default=None,
        help="Experiment F's freeze.json for the dataset (default: two levels above --data)",
    )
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
            m = write(
                Path(args.config),
                Path(args.data),
                Path(args.out),
                rehearsal=args.rehearsal,
                f_freeze=Path(args.f_freeze) if args.f_freeze else None,
            )
            print(json.dumps({"written": args.out, "revision": m["git"]["revision"],
                              "config": m["config"]["canonical_sha256"],
                              "dataset": m["dataset"]["dataset_sha256"],
                              "split": m["dataset"]["split_sha256"],
                              "rental_corpus": m["f_freeze"]["rental_corpus"],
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
