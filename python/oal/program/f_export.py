"""Experiment F's split-specific exports and their verifying reader (ruling A of
docs/amendments-before-freeze.md, F's side; entries 77 and 79).

A fitting process (Experiment C's rankers, the Qwen trainer) never opens a file that holds an
offline test or hardware-holdout example: the builder writes one self-contained export per
fitting split, and the reader refuses everything else.

    RUN/exports/train/            the training split (3,584 accepted decisions at the full tier)
        rows.jsonl                the corpus rows of this split, canonical JSON, corpus order
        tensors.npz               self_job, peers, history, candidates, valid; row i = line i
        numeric.npz               the numeric companion (oal.ranker.demonstrations.DemoDataset)
        manifest.json             oal.f.export/1 (below)
    RUN/exports/dev/              the development (threshold-selection) split, same layout
    RUN/exports/qwen/             the rental bundle: train.jsonl, dev.jsonl, rejections.jsonl
                                  and report.json in the dataset tooling's format, row counts
                                  only (no label statistics); no test or holdout file

`manifest.json` (schema `oal.f.export/1`): `split`; `corpus` (protocol, profile, tier,
config_sha256, git revision, the whole corpus's rows_sha256); `rows`; `rows_by_stratum` and
the tier's `quota` per stratum; `parents` (sorted parent ids, F's whole-parent assignment);
`example_ids` in row order; `files` ({name: sha256}: the file bytes of rows.jsonl, the arrays
(`f_corpus.arrays_sha256`) of the two npz files). The freeze record (`freeze.json`, schema
oal.f.freeze/3) releases the SHA-256 of each manifest under `exports.<split>` and the bundle's
dataset, split and file hashes under `exports.qwen`.

`open_split(run_dir, split)` is the only way a fitting process should read a split. Before it
returns a row it verifies: the split is train or dev; the freeze record is the decision its
builder made (the sealed commitment verifies, every released field equals the copy sealed with
it, and under an evaluation freeze the program's decision record holds it); it is the current schema,
the production profile, the full tier and status frozen with every one of the ten leakage
checks passing, every integrity check passing, quotas met, every stratum available, a clean
tree and a sealed commitment; the build binding (the program freeze record held these
binaries, an evaluation freeze, and the binaries and native module the caller runs are the
ones the corpus was built with); the manifest's hash, every file hash, the quotas per stratum,
the parents against F's assignment (`f_corpus.assign`, hardware precedence), the sealed train/dev
partition (parents.json, hashed in the freeze record) and the seed registry's other namespaces.
`production=False` accepts a development rehearsal (development profile and status, any tier)
with every other check unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from oal.program import f_corpus as F

EXPORT_SCHEMA = "oal.f.export/1"
FIT_SPLITS = ("train", "dev")
EXPORTS = "exports"
BUNDLE = "qwen"


class ExportError(ValueError):
    """A refusal of the export reader."""


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _npz_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------
# Writing (called by the sealed builder, f_audit.finalize)
# ----------------------------------------------------------------------------


def write_exports(
    run_dir: Path, cfg: dict, info: dict, rows: list[dict], tens: dict, assembly: Path
) -> dict:
    """Write exports/train, exports/dev and the rental bundle exports/qwen. Returns the released
    hashes (manifest hashes and the bundle's dataset hashes)."""
    from oal.qwen import dataset
    from oal.qwen.canonical import file_sha256

    run_dir, assembly = Path(run_dir), Path(assembly)
    root = run_dir / EXPORTS
    if root.exists():
        shutil.rmtree(root)
    root.mkdir()
    quota = F.quotas(cfg, info["tier"])
    corpus = {
        "protocol": cfg["protocol"],
        "profile": info["profile"],
        "tier": info["tier"],
        "config_sha256": F.config_sha256(cfg),
        "rows_sha256": file_sha256(run_dir / "rows.jsonl"),
    }
    released: dict[str, Any] = {}
    for split in FIT_SPLITS:
        idx = [i for i, r in enumerate(rows) if r["fork"]["audit"]["split"] == split]
        d = root / split
        d.mkdir()
        F._write_jsonl(d / "rows.jsonl", [rows[i] for i in idx])
        np.savez_compressed(d / "tensors.npz", **{k: tens[k][idx] for k in F.OBS})
        numeric_src = assembly / "numeric" / f"{split}.npz"
        if numeric_src.exists():
            shutil.copyfile(numeric_src, d / "numeric.npz")
        files = {
            "rows.jsonl": _sha_file(d / "rows.jsonl"),
            "tensors.npz": F.arrays_sha256(_npz_arrays(d / "tensors.npz")),
        }
        if (d / "numeric.npz").exists():
            files["numeric.npz"] = F.arrays_sha256(_npz_arrays(d / "numeric.npz"))
        manifest = {
            "schema": EXPORT_SCHEMA,
            "split": split,
            "corpus": corpus,
            "rows": len(idx),
            "rows_by_stratum": dict(sorted(Counter(rows[i]["stratum"] for i in idx).items())),
            "quota": {s: q for (sp, s), q in sorted(quota.items()) if sp == split},
            "parents": sorted({rows[i]["parent"] for i in idx}, key=int),
            "example_ids": [dataset.example_id(rows[i]) for i in idx],
            "files": files,
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        released[split] = {"manifest_sha256": _sha_file(d / "manifest.json")}
    # The rental bundle: train and dev only, in the dataset tooling's format.
    h = F.holdout_stratum(cfg)
    holdout = dataset.HoldoutSpec(
        {h["holdout_name"]: sorted({f["name"] for f in h["_families"]})}
        if h and h["_families"]
        else {}
    )
    max_length = int(cfg["max_tokens"]) - int(cfg["template_overhead"])
    built = dataset.build(list(enumerate(rows, start=1)), holdout=holdout, max_length=max_length)
    built.input_sha256 = file_sha256(run_dir / "rows.jsonl")
    bundle = dataset.fitting_only(built)
    report = dataset.write(bundle, root / BUNDLE, label_statistics=False)
    released[BUNDLE] = {
        "dataset_sha256": report["dataset_sha256"],
        "split_sha256": report["split_sha256"],
        "files": report["files"],
    }
    return released


# ----------------------------------------------------------------------------
# Reading (the only entry point of a fitting process)
# ----------------------------------------------------------------------------


@dataclass
class Export:
    """One verified fitting split."""

    split: str
    rows: list[dict]
    tensors: dict[str, np.ndarray]
    numeric_path: Path | None
    manifest: dict
    freeze: dict

    @property
    def example_ids(self) -> list[str]:
        return list(self.manifest["example_ids"])


def freeze_problems(doc: Any, run_dir: Path, *, production: bool = True) -> list[str]:
    """Why the released freeze record `doc` of the corpus in `run_dir` is not a corpus a
    fitting process may read. Empty when it is. Every field read here is first bound to the
    decision (`f_audit.decision_problems`: the sealed commitment, every released field against
    the copy sealed with it, and the program's decision record under an evaluation freeze), so
    an edited pass bit, status, quota or tier is refused. Messages name the failing property;
    values are never part of a released record."""
    from oal.program import f_audit

    if not isinstance(doc, dict):
        return ["no Experiment F corpus freeze (run_f.sh eval writes runs/program/f/eval)"]
    out = []
    if doc.get("schema") != f_audit.FREEZE_SCHEMA:
        out.append(f"schema {doc.get('schema')!r}, not {f_audit.FREEZE_SCHEMA} (older is refused)")
    else:
        out += [f"decision: {p}" for p in f_audit.decision_problems(Path(run_dir), doc)]
    if production:
        if doc.get("profile") != "production":
            out.append(f"profile {doc.get('profile')!r}, not production (a development corpus)")
        if doc.get("tier") != "full":
            out.append(f"tier {doc.get('tier')!r}, not full (a reduced F blocks C)")
        if doc.get("status") != "frozen":
            out.append(_status_problem(doc))
        if (doc.get("program_freeze") or {}).get("mode") != "eval" or (
            doc.get("program_freeze") or {}
        ).get("frozen") is not True:
            out.append("not built under an evaluation program freeze")
    elif doc.get("status") not in ("frozen", "development"):
        out.append(_status_problem(doc))
    leak = (doc.get("checks") or {}).get("leakage") or {}
    ids = sorted(int(k) for k in leak if str(k).isdigit())
    if ids != list(range(1, 11)):
        out.append(f"the freeze record does not hold all ten leakage checks ({len(ids)} found)")
    failing = sorted(int(k) for k, v in leak.items() if (v or {}).get("status") != "pass")
    if failing:
        out.append(f"leakage checks {failing} did not pass")
    for name, ok in sorted(((doc.get("checks") or {}).get("integrity") or {}).items()):
        if ok is not True:
            out.append(f"integrity check {name} did not pass")
    if not (doc.get("checks") or {}).get("integrity"):
        out.append("no integrity checks recorded")
    if (doc.get("quotas_met") or {}).get("all") is not True:
        out.append("quotas not met")
    unavailable = [n for n, s in (doc.get("strata") or {}).items() if not s.get("available")]
    if unavailable or not doc.get("strata"):
        out.append(f"strata unavailable: {unavailable}")
    if not (doc.get("git") or {}).get("clean"):
        out.append("frozen from a dirty work tree")
    if not ((doc.get("sealed") or {}).get("commitment")):
        out.append("partitions not sealed (no sealed commitment)")
    if (doc.get("program_freeze") or {}).get("holds_this_build") is not True:
        out.append("the program freeze record does not hold the build that made the corpus")
    return out


def _status_problem(doc: dict) -> str:
    reasons = "; ".join(doc.get("reasons") or [])
    return f"status {doc.get('status')!r}, not frozen" + (f" ({reasons})" if reasons else "")


def current_build() -> dict | None:
    """The binaries and native module this process runs, as the freeze record names them."""
    from oal.program import freeze as programfreeze

    try:
        import oal_engine

        bins = programfreeze.build_identity(F.oal_binary())
        return {"binaries_sha256": bins, "module_sha256": programfreeze.native_sha256(
            oal_engine.__file__)}  # fmt: skip
    except (ImportError, OSError, ValueError):
        return None


def open_split(
    run_dir: Path, split: str, *, production: bool = True, build: dict | None = None
) -> Export:
    """Verify and read one fitting split of a frozen corpus (see the module docstring)."""
    run_dir = Path(run_dir)
    if split not in FIT_SPLITS:
        raise ExportError(
            f"split {split!r} is not exported: a fitting process reads only {list(FIT_SPLITS)}; "
            "offline test and hardware-holdout rows stay sealed"
        )
    try:
        doc = json.loads((run_dir / "freeze.json").read_text())
    except (OSError, json.JSONDecodeError):
        doc = None
    problems = freeze_problems(doc, run_dir, production=production)
    if problems:
        raise ExportError("refused: " + "; ".join(problems))
    build = build if build is not None else current_build()
    native = doc.get("native") or {}
    if build is None:
        problems.append("the caller's build cannot be identified (binaries or native module)")
    else:
        held = native.get("binaries_sha256") or {}
        for name, sha in sorted((build.get("binaries_sha256") or {}).items()):
            if held.get(name) != sha:
                problems.append(f"{name} differs from the build that made the corpus")
        if not build.get("binaries_sha256"):
            problems.append("the caller's binaries are not identified")
        if build.get("module_sha256") != native.get("module_sha256"):
            problems.append("the native module differs from the one that made the corpus")
    d = run_dir / EXPORTS / split
    rec = (doc.get("exports") or {}).get(split) or {}
    try:
        manifest_sha = _sha_file(d / "manifest.json")
        manifest = json.loads((d / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise ExportError(f"refused: export {split} unreadable: {e}") from e
    if manifest_sha != rec.get("manifest_sha256"):
        problems.append(f"exports/{split}/manifest.json is not the one the freeze record holds")
    if manifest.get("schema") != EXPORT_SCHEMA or manifest.get("split") != split:
        problems.append(f"exports/{split}/manifest.json is not an {EXPORT_SCHEMA} {split} manifest")
    corpus = manifest.get("corpus") or {}
    for key in ("profile", "tier"):
        if corpus.get(key) != doc.get(key):
            problems.append(f"the export's {key} is not the freeze record's")
    if corpus.get("rows_sha256") != (doc.get("inputs") or {}).get("rows_sha256"):
        problems.append("the export comes from other corpus rows")
    files = manifest.get("files") or {}
    for name in ("rows.jsonl", "tensors.npz"):
        if name not in files:
            problems.append(f"the manifest names no {name}")
    if problems:
        raise ExportError("refused: " + "; ".join(problems))
    if _sha_file(d / "rows.jsonl") != files["rows.jsonl"]:
        problems.append("rows.jsonl differs from its manifest")
    tensors = _npz_arrays(d / "tensors.npz")
    if F.arrays_sha256(tensors) != files["tensors.npz"]:
        problems.append("tensors.npz differs from its manifest")
    numeric = d / "numeric.npz"
    if "numeric.npz" in files and F.arrays_sha256(_npz_arrays(numeric)) != files["numeric.npz"]:
        problems.append("numeric.npz differs from its manifest")
    rows = F.read_jsonl(d / "rows.jsonl")
    problems += _row_problems(run_dir, doc, manifest, rows, tensors, split)
    if problems:
        raise ExportError("refused: " + "; ".join(problems[:10]))
    return Export(split, rows, tensors, numeric if "numeric.npz" in files else None, manifest, doc)


def _row_problems(run_dir, doc, manifest, rows, tensors, split) -> list[str]:
    from oal.program import seeds as seedreg
    from oal.qwen.dataset import example_id

    cfg = F.load_config()
    out = []
    if F.config_sha256(cfg) != (doc.get("config") or {}).get("sha256"):
        out.append("f_corpus.toml is not the configuration the corpus was frozen with")
    if len(rows) != manifest.get("rows") or any(len(v) != len(rows) for v in tensors.values()):
        out.append("row and tensor counts differ from the manifest")
    if [example_id(r) for r in rows] != manifest.get("example_ids"):
        out.append("example ids differ from the manifest")
    quota = {s: q for (sp, s), q in F.quotas(cfg, doc["tier"]).items() if sp == split}
    have = Counter(r["stratum"] for r in rows)
    if manifest.get("quota") != quota or dict(have) != {s: q for s, q in quota.items() if q}:
        out.append(f"rows per stratum are not the {doc['tier']} tier's {split} quotas")
    parents = sorted({r["parent"] for r in rows}, key=int)
    if parents != manifest.get("parents"):
        out.append("parents differ from the manifest")
    if len(parents) < math.ceil(len(rows) / 4):
        out.append("fewer than rows/4 distinct parents")
    cache: dict = {}
    wrong = [
        r["parent"]
        for r in rows
        if r["fork"]["audit"]["split"] != split or F.assign(cfg, r["parent"], cache).split != split
    ]
    if wrong:
        out.append(f"parents not assigned to {split} by F's assignment: {wrong[:5]}")
    try:
        sealed_parts = json.loads((Path(run_dir) / "parents.json").read_text())
        ok_hash = _sha_file(Path(run_dir) / "parents.json") == (doc.get("inputs") or {}).get(
            "parents_sha256"
        )
    except (OSError, json.JSONDecodeError):
        sealed_parts, ok_hash = {}, False
    if not ok_hash or (sealed_parts.get("splits") or {}).get(split) != parents:
        out.append("parents differ from the sealed partition (parents.json)")
    reg = seedreg.load()
    ids = np.array([int(p) for p in parents], np.uint64)
    for name in seedreg.all_names(reg):
        if name == (doc.get("source") or {}).get("namespace"):
            continue
        hit = int(np.isin(ids, seedreg.expand(reg, name)).sum())
        if hit:
            out.append(f"{hit} parents are in the {name} namespace")
    return out


if __name__ == "__main__":
    import sys

    sys.exit(F.library_only_main("f_export", sys.argv[1:]))
