"""The program freeze record (protocol section 1.3; decision record, amendment 1).

    python -m oal.program.freeze --mode eval [--runs runs/program] [--oal-bin PATH]

Writes ``<runs>/freeze.json`` (``freeze-dev.json`` for a development run) before any scored
row. It records the git revision, the lock-file hashes, the native module and binary hashes,
the observation schema digest, the seed registry hash, the frozen policy files, the protocol
hash, the registration and its decision records (the SHA-256 of each and one digest over them;
an evaluation freeze refuses to be written without all four), the analysis code hash, the Rust toolchain (``rustc -vV`` and the channel pinned in
``rust-toolchain.toml``) and the machine. The evaluation freeze refuses a dirty work tree
(``OAL_ALLOW_DIRTY=1`` overrides and the record then says ``frozen: false``) and a seed registry
that is not the reviewed one (``seeds.REVIEWED_SHA256``; ``seed_registry_reviewed`` records it).

Every run and resumed shard is bound to one fingerprint: the hash of everything above except
the machine and the times. A second call with the same fingerprint records a resume; a call
with a different fingerprint is refused (exit 2), so a run is never silently resumed against a
different build, schema, seed registry, policy or protocol. The fingerprint does not cover the
dirty state, so a resume from a dirty tree is recorded with its paths and sets the record (and
the run's binding) to ``frozen: false``: the report gives no confirmatory verdict from it.

A new evaluation record also lists, outside the fingerprint, every earlier evaluation freeze of
the same runs directory (``earlier_evaluation_freezes``): a new commit after an earlier freeze,
for example after the entry gates' retries were spent without a verdict, is disclosed with the
run that replaced it. A new evaluation freeze is refused (exit 2) while the runs directory
records a held-out study started, or a decision of F, under another evaluation freeze
(``held_out_work``: every evaluation steps file and F decision record anywhere under the runs
directory, ``attic/`` and renamed copies included; a launch that ran no command, or whose
attempts were all refused while no binding, row or decision of that study exists anywhere
there, started nothing).

Every runner (``run_a.sh`` ... ``run_f.sh``) makes the same check before it writes a row,
through ``program_freeze`` in ``experiments/program/common.sh``: ``--bind LETTER --run-dir
DIR`` writes or resumes this one record and binds the run directory to its fingerprint
(``freeze-binding.json``), refusing a held-out directory bound to another build.

Every summary and analysis written from a run directory records :func:`analysis_binding`: the
sha256 of its rows, the fingerprint the directory is bound to and the analysis code digest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

from oal.program import write_atomic

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "oal.program.freeze/1"
ANALYSIS_CODE = (
    "python/oal/program",
    "python/oal/stats",
    "python/oal/report",
)
FROZEN_FILES = (
    "experiments/program/seeds.toml",
    "experiments/program/a_policies.toml",
    "experiments/program/f_corpus.toml",
    "experiments/program/frozen",
    "scenarios/families/prereg-a",
    "scenarios/families/prereg-b-light.toml",
    "scenarios/families/prereg-b-heavy.toml",
    "scenarios/families/prereg-c-judgment.toml",
    "scenarios/families/prereg-f",
    "scenarios/mission-e.toml",
)
# The decision records of the registration (docs/preregistration.md section 12 points to them),
# hashed into every freeze record: the rulings and deviation entries that bound the run.
DECISION_RECORDS = (
    "docs/amendments.md",
    "docs/amendments-experiment-f.md",
    "docs/amendments-before-freeze.md",
)
# The registration itself, bound with its decision records: the freeze holds the SHA-256 of
# each of these four files (`decision_records_sha256`) and one digest over them
# (`decision_record_sha256`), both inside the fingerprint, so a resume or a runner's binding
# refuses a run whose registration or decision records changed after the freeze. An
# evaluation freeze refuses to be written without all four.
REGISTRATION = "docs/preregistration.md"
BOUND_RECORDS = (REGISTRATION, *DECISION_RECORDS)
# The key under which `--decision-record` (OAL_DECISION_RECORD) adds one more file.
EXTRA_RECORD = "OAL_DECISION_RECORD"
# The build identity of every runner, A to F: the SHA-256 of the bytes of each of these
# binaries, all built by `cargo build --release -p oal-cli --bins` into one directory, with the
# path remapping of `program_cargo_env` (experiments/program/common.sh, also used by check.sh),
# so the identity does not depend on where the checkout is. The native module is built the same
# way (`program_native`).
# `oal` writes the same digest into every sweep row (binary_sha256) and refuses to run unless
# the record holds it (`oal sweep --freeze`; crates/oal-cli/src/provenance.rs); C's analysis,
# F's corpus freeze and D's pilot build fields compare against it through `binary_sha256`.
# One definition, here.
BINARIES = ("oal", "oal-mission", "oal-judgment")
# How those binaries and the native module are built: `program_cargo_env` exports this name as
# OAL_BUILD_SCHEME (PROGRAM_BUILD_SCHEME in common.sh). An evaluation freeze refuses binaries
# built any other way: their SHA-256 would depend on the checkout's path.
BUILD_SCHEME = "release-remapped/1"


# The pinned toolchain (rust-toolchain.toml at the repository root). The frozen binary pins
# reproduce only with this compiler, so the record holds `rustc -vV` and an evaluation freeze
# of built binaries refuses another rustc release.
TOOLCHAIN_FILE = "rust-toolchain.toml"


class FreezeError(RuntimeError):
    """The freeze cannot be written: dirty tree, mismatched schema or changed inputs."""


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def binary_sha256(path: Path | str) -> str:
    """The build identity of one binary: the SHA-256 of its bytes."""
    return _sha(Path(path))


def build_identity(oal_bin: Path | str) -> dict[str, str]:
    """``{name: binary_sha256}`` of every :data:`BINARIES` member present beside ``oal_bin``."""
    d = Path(oal_bin).parent
    return {name: binary_sha256(d / name) for name in BINARIES if (d / name).exists()}


def native_extension(spec_origin: Path | str) -> Path | None:
    """The compiled extension of the ``oal_engine`` package whose ``__init__`` is
    ``spec_origin``: the one file whose bytes change with the build (the package's
    ``__init__.py`` is the same shim in every build)."""
    d = Path(spec_origin).parent
    so = sorted(p for p in d.iterdir() if p.suffix in (".so", ".pyd") or ".so." in p.name)
    return so[0] if so else None


def native_sha256(spec_origin: Path | str) -> str | None:
    """The build identity of the native module: the SHA-256 of its compiled extension, the
    value the freeze record (``native_module_sha256``), Experiment D's build fields
    (``oal_engine_sha256``) and Experiment F's freeze (``native.module_sha256``) all hold."""
    so = native_extension(spec_origin)
    return _sha(so) if so else None


def tree_hash(root: Path, rel: str) -> dict[str, str]:
    """sha256 of every file under ``rel`` (a file or a directory), by repository path."""
    p = root / rel
    if p.is_file():
        return {rel: _sha(p)}
    if not p.is_dir():
        return {}
    return {
        str(f.relative_to(root)): _sha(f)
        for f in sorted(p.rglob("*"))
        if f.is_file() and "__pycache__" not in f.parts
    }


def digest(mapping: Mapping[str, str]) -> str:
    """One sha256 over a sorted path → hash mapping."""
    h = hashlib.sha256()
    for k in sorted(mapping):
        h.update(f"{k}\0{mapping[k]}\n".encode())
    return h.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def dirty_paths(root: Path) -> list[str]:
    """Uncommitted changes of the work tree (untracked files included)."""
    return [ln for ln in git(root, "status", "--porcelain").splitlines() if ln.strip()]


def analysis_code_digest(root: Path = REPO) -> str:
    """One sha256 over the Python analysis code (:data:`ANALYSIS_CODE`)."""
    code: dict[str, str] = {}
    for rel in ANALYSIS_CODE:
        code.update({k: v for k, v in tree_hash(root, rel).items() if k.endswith(".py")})
    return digest(code)


def native_module() -> dict:
    """Hash and schema digest of the importable native module ``oal_engine``, or the reason
    it is unavailable."""
    spec = importlib.util.find_spec("oal_engine")
    if spec is None or not spec.origin:
        return {"available": False, "reason": "oal_engine is not importable"}
    so = native_extension(spec.origin)
    out: dict = {
        "available": True,
        "path": str(so or spec.origin),
        "sha256": native_sha256(spec.origin),
    }
    try:
        from ..env import native_layout

        out["schema_digest"] = native_layout().get("schema_digest")
    except Exception as e:  # noqa: BLE001 - recorded, and checked by the caller
        out["schema_error"] = f"{type(e).__name__}: {e}"
    return out


def pinned_channel(root: Path = REPO) -> str | None:
    """The ``channel`` of ``rust-toolchain.toml``, or None without one."""
    import tomllib

    try:
        return str(tomllib.loads((root / TOOLCHAIN_FILE).read_text())["toolchain"]["channel"])
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError):
        return None


def rust_toolchain(root: Path = REPO) -> dict:
    """``rustc -vV`` as run in ``root`` (where rustup honours rust-toolchain.toml), parsed into
    its fields, with the pinned channel beside it. ``rustc`` is None when it cannot be run."""
    out: dict = {"pinned_channel": pinned_channel(root), "rustc": None}
    try:
        text = subprocess.run(
            ["rustc", "-vV"], cwd=root, capture_output=True, text=True, check=True, timeout=120
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return out
    fields = {}
    for line in text.splitlines()[1:]:
        k, sep, v = line.partition(":")
        if sep:
            fields[k.strip()] = v.strip()
    out["rustc"] = {"version": text.splitlines()[0].strip() if text else "", **fields}
    return out


def machine() -> dict:
    info = {
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal", "MemAvailable")):
                k, v = line.split(":")
                info[k.strip().lower() + "_kib"] = int(v.split()[0])
    except OSError:
        pass
    return info


# ----- the frozen pins ---------------------------------------------------------------------
# Three committed or locked records pin a build: frozen/rstar.json (the SHA-256 of A's
# development rows, every one of which carries the `oal` that wrote it), frozen/rstar_age.json
# (the `oal-judgment` that refitted R*age) and the E eligibility mask (the `oal-mission` and
# the commit that locked it, e/dev/eligibility.json). Each must name the binaries this tree
# builds; the evaluation freeze refuses otherwise, and the checklist reports it, each with the
# command that refreezes it. Nothing here refreezes anything.
PIN_REFREEZE = {
    "rstar": "experiments/program/run_a.sh dev --workers 8 --refreeze, then commit "
    "experiments/program/frozen/rstar.json",
    "rstar_age": "experiments/program/run_c.sh dev --workers 8, then commit "
    "experiments/program/frozen/rstar_age.json",
    "mask": "experiments/program/run_e.sh dev --workers 8 on a clean tree of this commit "
    "(move an e/dev directory of another commit aside first)",
}
PIN_WHAT = {
    "rstar": "frozen/rstar.json names A's development rows written by this tree's oal",
    "rstar_age": "frozen/rstar_age.json pins this tree's oal-judgment",
    "mask": "the E eligibility mask was locked by this tree's oal-mission on this commit",
}


def _jsonl_field(path: Path, key: str) -> set:
    out = set()
    with path.open() as fh:
        for line in fh:
            if line.strip():
                try:
                    out.add(json.loads(line).get(key))
                except (ValueError, AttributeError):
                    out.add(None)
    return out


def pin_check(
    name: str, root: Path, runs: Path, binaries: Mapping[str, str], head: str | None
) -> tuple[str, str]:
    """``(status, detail)`` of one frozen pin against ``binaries`` (``{name: sha256}`` of this
    tree's build): ``pass``, ``fail`` (the pin names another build) or ``missing`` (it cannot
    be verified here)."""
    frozen = root / "experiments" / "program" / "frozen"
    if name == "rstar_age":
        try:
            pin = (json.loads((frozen / "rstar_age.json").read_text()).get("binary") or {}).get(
                "sha256"
            )
        except (OSError, ValueError):
            pin = None
        built = binaries.get("oal-judgment")
        if not pin:
            return "missing", "rstar_age.json holds no binary pin"
        if not built:
            return "missing", "no oal-judgment of this tree to compare"
        if pin != built:
            return "fail", f"pinned oal-judgment {pin[:12]}, this tree builds {built[:12]}"
        return "pass", f"oal-judgment {pin[:12]}"
    if name == "rstar":
        try:
            pin = json.loads((frozen / "rstar.json").read_text()).get("rows_sha256")
        except (OSError, ValueError):
            pin = None
        rows = runs / "a" / "dev" / "rows.jsonl"
        built = binaries.get("oal")
        if not pin:
            return "missing", "rstar.json holds no rows_sha256"
        if not built:
            return "missing", "no oal of this tree to compare"
        if not rows.is_file():
            return "missing", f"no development rows at {rows} to verify rows_sha256 against"
        if _sha(rows) != pin:
            return "missing", (
                f"the development rows at {rows} are not the rows rstar.json was tuned on "
                f"(rows_sha256 {pin[:12]})"
            )
        shas = _jsonl_field(rows, "binary_sha256")
        if shas != {built}:
            got = ", ".join(sorted(str(x)[:12] for x in shas))
            return (
                "fail",
                f"the tuned rows were written by oal {got}, this tree builds {built[:12]}",
            )
        return "pass", f"rows {pin[:12]} written by oal {built[:12]}"
    if name == "mask":
        path = runs / "e" / "dev" / "eligibility.json"
        try:
            m = json.loads(path.read_text())
        except (OSError, ValueError):
            return "missing", f"no eligibility mask at {path}"
        fp = m.get("fingerprint") or {}
        built = binaries.get("oal-mission")
        if not built:
            return "missing", "no oal-mission of this tree to compare"
        if fp.get("binary_sha256") != built:
            return "fail", (
                f"locked by oal-mission {str(fp.get('binary_sha256'))[:12]}, this tree builds "
                f"{built[:12]}"
            )
        if head is not None and fp.get("revision") != head:
            return "fail", f"locked on commit {str(fp.get('revision'))[:12]}, not {head[:12]}"
        if fp.get("tree_dirty", True):
            return "fail", "locked from a dirty tree"
        return "pass", f"oal-mission {built[:12]} on {str(fp.get('revision'))[:12]}"
    raise ValueError(f"unknown pin {name!r}")


def stale_pins(root: Path, runs: Path, binaries: Mapping[str, str], head: str | None) -> list[str]:
    """Every frozen pin that does not name this build, each with the command that refreezes
    it (empty when all three do)."""
    out = []
    for name, command in PIN_REFREEZE.items():
        status, detail = pin_check(name, root, runs, binaries, head)
        if status != "pass":
            out.append(f"{PIN_WHAT[name]}: {status}: {detail}; refreeze: {command}")
    return out


def decision_records(root: Path = REPO, extra: Path | None = None) -> dict[str, str | None]:
    """The SHA-256 of the registration and each decision record (None for an absent file),
    plus ``extra`` (``--decision-record``) under ``OAL_DECISION_RECORD:<name>``."""
    rec: dict[str, str | None] = {
        rel: _sha(root / rel) if (root / rel).is_file() else None for rel in BOUND_RECORDS
    }
    if extra is not None:
        rec[f"{EXTRA_RECORD}:{extra.name}"] = _sha(extra)
    return rec


def decision_record_digest(records: Mapping[str, str | None]) -> str | None:
    """One digest over :func:`decision_records`; None while any of them is absent."""
    if not records or any(v is None for v in records.values()):
        return None
    return digest({k: str(v) for k, v in records.items()})


def build_record(
    mode: str,
    *,
    root: Path = REPO,
    oal_bin: Path | None = None,
    allow_dirty: bool = False,
    decision_record: Path | None = None,
    workers: int | None = None,
    runs: Path | None = None,
) -> dict:
    """The freeze record for ``mode`` (dev or eval). Raises :class:`FreezeError` when the
    evaluation tree is dirty, the native schema differs from the committed layout, or (with
    the built binaries and ``runs``) a frozen pin does not name this build (:func:`stale_pins`)."""
    if mode not in ("dev", "eval"):
        raise ValueError("mode is dev or eval")
    dirty = dirty_paths(root)
    if dirty and mode == "eval" and not allow_dirty:
        raise FreezeError(
            f"the evaluation freeze needs a clean work tree; {len(dirty)} uncommitted change(s), "
            f"first: {dirty[0].strip()}"
        )
    layout = json.loads((root / "crates/oal-contract/fixtures/layout.json").read_text())
    native = native_module()
    if native.get("schema_digest") and native["schema_digest"] != layout.get("schema_digest"):
        raise FreezeError(
            f"native schema {native['schema_digest']} differs from the committed layout "
            f"{layout.get('schema_digest')}"
        )
    if mode == "eval" and not native.get("schema_digest"):
        raise FreezeError(f"the evaluation freeze needs the native module: {native}")
    frozen: dict[str, str] = {}
    for rel in FROZEN_FILES:
        frozen.update(tree_hash(root, rel))
    # The build identity (BINARIES, binary_sha256) and how it was built (BUILD_SCHEME).
    binaries = build_identity(oal_bin) if oal_bin is not None else {}
    scheme = os.environ.get("OAL_BUILD_SCHEME") or None
    if mode == "eval" and binaries and scheme != BUILD_SCHEME:
        raise FreezeError(
            f"the evaluation freeze needs binaries built by program_build (build scheme "
            f"{BUILD_SCHEME}, path-independent), not {scheme!r}"
        )
    toolchain = rust_toolchain(root)
    if mode == "eval" and binaries:
        release = (toolchain.get("rustc") or {}).get("release")
        if not toolchain["pinned_channel"] or release != toolchain["pinned_channel"]:
            raise FreezeError(
                f"the evaluation freeze needs the pinned Rust toolchain: {TOOLCHAIN_FILE} "
                f"channel {toolchain['pinned_channel']!r}, rustc release {release!r} "
                "(the frozen binary pins reproduce only with the pinned compiler)"
            )
    if mode == "eval" and binaries and runs is not None:
        stale = stale_pins(root, runs, binaries, git(root, "rev-parse", "HEAD"))
        if stale:
            raise FreezeError(
                "the evaluation freeze refuses frozen pins that do not name this build:\n  "
                + "\n  ".join(stale)
            )
    from oal.program import seeds

    registry_sha = _sha(root / "experiments/program/seeds.toml")
    if mode == "eval" and seeds.pin_problem(digest=registry_sha):
        raise FreezeError(str(seeds.pin_problem(digest=registry_sha)))
    records = decision_records(root, decision_record)
    absent_records = [rel for rel, h in records.items() if h is None]
    if mode == "eval" and absent_records:
        raise FreezeError(
            "the evaluation freeze binds the registration and its decision records by SHA-256; "
            f"absent: {', '.join(absent_records)}"
        )
    if mode == "eval":
        # B's empty-prefix convention is disclosed in the deviation log before opening, and the
        # report cites that entry by number (report.B_CONVENTION_ENTRY).
        from oal.program import report

        why = report.b_convention_problem(report.deviation_entries(root))
        if why:
            raise FreezeError(f"the evaluation freeze needs B's convention disclosed: {why}")
    inputs = {
        "git_revision": git(root, "rev-parse", "HEAD"),
        "rust_toolchain": toolchain,
        "cargo_lock_sha256": _sha(root / "Cargo.lock"),
        "uv_lock_sha256": _sha(root / "python" / "uv.lock"),
        "native_module_sha256": native.get("sha256"),
        "binaries_sha256": binaries,
        "build_scheme": scheme,
        "schema_digest": layout.get("schema_digest"),
        "layout_sha256": _sha(root / "crates/oal-contract/fixtures/layout.json"),
        "seed_registry_sha256": registry_sha,
        "frozen_files": frozen,
        "frozen_files_digest": digest(frozen),
        "protocol_sha256": _sha(root / "docs/preregistration.md"),
        "analysis_code_digest": analysis_code_digest(root),
        # The registration and its decision records (rulings, amendments, deviation entries),
        # bound by every freeze so the report and the checklist can show which text bound the
        # run: one SHA-256 per file and one digest over them (BOUND_RECORDS).
        "decision_record_sha256": decision_record_digest(records),
        "decision_records_sha256": records,
    }
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return {
        "schema": SCHEMA,
        "protocol": "OAL-CPU-01",
        "mode": mode,
        "frozen": mode == "eval" and not dirty,
        "work_tree_clean": not dirty,
        # Outside the fingerprint (the registry's hash is in it): the reviewed registry or not.
        "seed_registry_reviewed": registry_sha == seeds.REVIEWED_SHA256,
        "dirty_paths": dirty[:50],
        **inputs,
        "native_module": native,
        "fingerprint": fingerprint,
        "machine": machine(),
        "workers": workers,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "resumes": [],
    }


def _invocation(record: Mapping, *, machine: bool = False) -> dict:
    """One invocation's entry in a freeze or binding history: when, and whether its tree was
    frozen."""
    out = {
        "utc": record["created_utc"],
        "frozen": record["frozen"],
        "work_tree_clean": record.get("work_tree_clean") is True,
    }
    if record.get("dirty_paths"):
        out["dirty_paths"] = list(record["dirty_paths"])[:50]
    if machine:
        out["machine"] = record["machine"]
    return out


def freeze_path(runs: Path, mode: str) -> Path:
    return runs / ("freeze.json" if mode == "eval" else "freeze-dev.json")


GATES_STEP = ("gates", "G0-G6")  # the launcher's step name and tier for the entry gates


def earlier_evaluation_freezes(runs: Path, fingerprint: str) -> list[dict]:
    """The evaluation freezes this runs directory ran under before the one with
    ``fingerprint``: every other fingerprint of the steps file and every superseded record set
    aside in ``attic/``. For each: its revision when its record was kept, what its entry gates
    came to (``verdict``, ``retries spent``: three attempts that never wrote a verdict,
    ``incomplete`` or ``not run``), the per-gate statuses of its kept gates record, and the
    studies it started. A new evaluation freeze records this list outside its fingerprint, so
    a new commit after an earlier freeze is disclosed with the run, whatever the report shows;
    ``disclosure`` says what kind of restart it was."""
    from oal.program import launch

    steps = runs / "steps.jsonl"
    try:
        rows = launch._read_rows(steps)
    except ValueError as e:
        raise FreezeError(f"the steps file cannot be read for earlier freezes: {e}") from e
    order = [r.get("freeze_fingerprint") for r in rows]
    kept: dict[str, dict] = {}
    for kind in ("freeze", "gates"):
        for p in sorted(runs.glob(f"attic/*/{kind}.json")):
            try:
                doc = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            fp = doc.get("fingerprint" if kind == "freeze" else "freeze_fingerprint")
            if isinstance(doc, dict) and fp and (kind == "gates" or doc.get("mode") == "eval"):
                kept.setdefault(fp, {}).setdefault(kind, (p, doc))
                order.append(fp)
    out = []
    for fp in dict.fromkeys(f for f in order if isinstance(f, str) and f and f != fingerprint):
        mine = [r for r in rows if r.get("freeze_fingerprint") == fp]
        rec = launch.work_record(steps, GATES_STEP[0], fp, GATES_STEP[1])
        gate_lines = [r for r in mine if r.get("name") == GATES_STEP[0]]
        if rec["final"] is not None:
            gates = "verdict"
        elif rec["spent"] > 2 or any(r.get("status") == "not run" for r in gate_lines):
            gates = "retries spent"
        else:
            gates = "incomplete" if gate_lines else "not run"
        started = sorted(
            {
                str(r.get("name"))
                for r in mine
                if r.get("status") == "started" and r.get("name") != GATES_STEP[0]
            }
        )
        fz = kept.get(fp, {}).get("freeze")
        gz = kept.get(fp, {}).get("gates")
        if started:
            # Written only while no held-out work is recorded (write_freeze): these launches
            # ran no command, or were refused before they touched held-out work.
            disclosure = (
                "a new commit after launches of held-out studies that ran no command or were "
                "refused before any held-out binding, row or decision"
            )
        elif gates == "retries spent":
            disclosure = (
                "a new commit after the entry gates' retries were spent without a verdict, "
                "before any held-out row"
            )
        else:
            disclosure = "a new commit before any held-out row"
        out.append(
            {
                "fingerprint": fp,
                "git_revision": fz[1].get("git_revision") if fz else None,
                "created_utc": fz[1].get("created_utc") if fz else None,
                "record": str(fz[0].relative_to(runs)) if fz else None,
                "gates": gates,
                "gates_attempts": rec["attempts"],
                "gates_retries_spent": rec["spent"],
                "gates_record": None
                if gz is None
                else {
                    "path": str(gz[0].relative_to(runs)),
                    "complete": gz[1].get("complete") is True,
                    "statuses": {
                        g: (v or {}).get("status")
                        for g, v in sorted((gz[1].get("gates") or {}).items())
                    },
                },
                "studies_started": started,
                "disclosure": disclosure,
            }
        )
    return out


# The notes of an attempt the launcher records without running its command (launch.py).
_NO_COMMAND = ("interrupted before the attempt started", "the window had ended before the attempt")


def _ran(end: Mapping) -> list[Mapping]:
    """The attempts of a launch's end line that ran its command."""
    return [
        a
        for a in end.get("attempts") or []
        if not (isinstance(a, Mapping) and a.get("note") in _NO_COMMAND)
    ]


def study_traces(runs: Path, letter: str) -> list[str]:
    """What anywhere under ``runs`` (``attic/`` and any other place included) shows held-out
    work of study ``letter`` touched: an evaluation freeze binding of that study (or any
    binding in one of its ``<letter>/eval`` directories), a non-empty JSON-lines file in such a
    directory, or, for F, a line of a program decision record."""
    from oal.program import f_audit

    out = []
    for p in sorted(runs.rglob("*")):
        rel = p.relative_to(runs).parts
        mine = any(a == letter and b == "eval" for a, b in pairwise(rel))
        try:
            if not p.is_file() or p.stat().st_size == 0:
                continue
            text = p.read_text(errors="replace") if p.name.startswith("freeze-binding") else ""
        except OSError:
            continue
        if p.name.startswith("freeze-binding"):
            try:
                doc = json.loads(text)
            except ValueError:
                doc = None
            ours = isinstance(doc, dict) and doc.get("experiment") == letter
            if mine or (ours and doc.get("mode") == "eval"):
                out.append(f"binding {'/'.join(rel)}")
        elif mine and ".jsonl" in p.name:
            out.append(f"rows {'/'.join(rel)}")
        elif letter == "f" and p.name.startswith(f_audit.DECISIONS):
            out.append(f"decision {'/'.join(rel)}")
    return out


def _evaluation_records(runs: Path, pattern: str) -> list[Path]:
    """Files under ``runs`` matching ``pattern`` that may record held-out work: a renamed or
    copied record (``steps.jsonl.1``, ``f-decisions.jsonl.bak``) is still one. A development
    steps file (``steps-dev.jsonl`` and its copies) records development work only, and a
    ``.torn`` side record holds only a line a crash cut short (``launch.keep_torn``): neither
    is read."""
    return [
        p
        for p in sorted(runs.rglob(pattern))
        if p.is_file() and not p.name.startswith("steps-dev") and not p.name.endswith(".torn")
    ]


def held_out_work(runs: Path, fingerprint: str) -> list[str]:
    """What this runs directory records of held-out work under evaluation freezes other than
    ``fingerprint``: every study (not the entry gates) a launch started in an evaluation steps
    file, and every decision of F in a program decision record, anywhere under ``runs``
    (``attic/`` or any other place a file was moved to, under any name that starts with
    ``steps`` and holds ``.jsonl``, or starts with ``f-decisions.jsonl``:
    :func:`_evaluation_records`). A start or decision found in several copies is listed once,
    at its first path. A new evaluation freeze is refused while any exists (``write_freeze``).
    A start whose launch ran no command (stopped before its first attempt, a window that had
    ended, a kill before the first attempt) is no held-out work, and neither is one whose
    attempts all ended refused (exit 2) while nothing anywhere under ``runs`` shows that study
    touched (``study_traces``): no binding, row or decision."""
    from oal.program import f_audit, launch

    out = []
    seen: set[str] = set()
    for steps in _evaluation_records(runs, "steps*.jsonl*"):
        try:
            rows = launch._read_rows(steps)
        except ValueError as e:
            raise FreezeError(f"{steps} cannot be read for earlier held-out work: {e}") from e
        ends = {
            r["launch_id"]: r for r in rows if r.get("status") != "started" and r.get("launch_id")
        }
        for r in rows:
            fp = r.get("freeze_fingerprint")
            name = str(r.get("name"))
            if r.get("status") != "started" or name == GATES_STEP[0] or fp == fingerprint:
                continue
            key = json.dumps(r, sort_keys=True)
            if key in seen:
                continue
            end = ends.get(r.get("launch_id")) if r.get("launch_id") else None
            if end is not None:
                ran = _ran(end)
                if not ran:
                    continue
                refused = all(
                    a.get("classification") == "refused" and a.get("exit") == launch.REFUSED
                    for a in ran
                )
                if refused and not study_traces(runs, name.split("@")[0]):
                    continue
            # Marked seen only when listed: each copy is judged on its own end rows.
            seen.add(key)
            out.append(f"{name} started under freeze {str(fp)[:16]} ({steps.relative_to(runs)})")
    for log in _evaluation_records(runs, f_audit.DECISIONS + "*"):
        try:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # a fragment a kill left decides nothing
            if not isinstance(rec, dict) or rec.get("program_freeze_fingerprint") == fingerprint:
                continue
            key = json.dumps(rec, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            fp = rec.get("program_freeze_fingerprint")
            out.append(f"F decided under freeze {str(fp)[:16]} ({log.relative_to(runs)})")
    return list(dict.fromkeys(out))


def write_freeze(runs: Path, record: dict) -> tuple[Path, str]:
    """Write the record, or record a resume when the same fingerprint is already frozen.
    Raises :class:`FreezeError` on a different fingerprint. Returns the path and
    ``"written"`` or ``"resumed"``. A new evaluation record lists the earlier evaluation
    freezes of the same runs directory (:func:`earlier_evaluation_freezes`)."""
    path = freeze_path(runs, record["mode"])
    runs.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("fingerprint") != record["fingerprint"]:
            changed = sorted(
                k
                for k in record
                if k in old
                and k not in ("machine", "created_utc", "resumes", "fingerprint", "workers")
                and old[k] != record[k]
            )
            if record["mode"] == "dev":
                old_path = path.with_name(f"freeze-dev.{old.get('created_utc', 'old')}.json")
                path.rename(old_path)
            else:
                raise FreezeError(
                    f"{path} was frozen with fingerprint {old.get('fingerprint', '?')[:16]}; "
                    f"this build differs ({', '.join(changed) or 'inputs'}). A held-out run is "
                    "never resumed against a different build. " + _stale_freeze_remedy(runs, old)
                )
        else:
            old.setdefault("resumes", []).append(_invocation(record, machine=True))
            # The fingerprint does not cover every file of the tree: a resume from a dirty tree
            # (OAL_ALLOW_DIRTY=1) keeps the fingerprint, so it unfreezes the whole record.
            if not record["frozen"]:
                old["frozen"] = False
            if record.get("work_tree_clean") is not True:
                old["work_tree_clean"] = False
            write_atomic(path, json.dumps(old, indent=2) + "\n")
            return path, "resumed"
    if record["mode"] == "eval":
        # A new commit after a held-out study has started never restarts the program, whatever
        # was moved aside (entry 153; the entry gates' spent retries alone allow one).
        work = held_out_work(runs, record["fingerprint"])
        if work:
            raise FreezeError(
                "this runs directory records held-out work under an earlier evaluation freeze ("
                + "; ".join(work)
                + "): a new evaluation freeze never restarts a program after a held-out study "
                "has started or F has decided, whatever was moved aside; that freeze is final"
            )
        # Outside the fingerprint: the disclosure of every earlier evaluation freeze.
        record = {
            **record,
            "earlier_evaluation_freezes": earlier_evaluation_freezes(runs, record["fingerprint"]),
        }
    write_atomic(path, json.dumps(record, indent=2) + "\n")
    return path, "written"


BINDING = "freeze-binding.json"
BINDING_SCHEMA = "oal.program.freeze.binding/1"


def _stale_freeze_remedy(runs: Path, old: dict) -> str:
    """What the operator does about an evaluation freeze of another build: nothing when a
    held-out run directory is bound to it (that freeze is final); otherwise it bound no
    held-out row, and its freeze, gates and plan records are moved aside together."""
    fp = old.get("fingerprint")
    bound = sorted(
        str(p.parent.relative_to(runs))
        for pattern in (f"*/eval/{BINDING}", f"*/eval/*/{BINDING}")  # D binds d/eval/pilot
        for p in runs.glob(pattern)
        if (binding(p.parent) or {}).get("fingerprint") == fp
    )
    if bound:
        return (
            f"Held-out run directories are bound to it ({', '.join(bound)}): that freeze is "
            "final, and this build cannot run them."
        )
    work = held_out_work(runs, "")
    if work:
        return (
            f"Held-out work is recorded under it ({'; '.join(work)}): that freeze is final, and "
            "this build cannot run it."
        )
    stamp = str(old.get("created_utc", "old")).replace(":", "")
    return (
        "No held-out run directory is bound to it, so it froze no held-out row: move "
        f"{runs}/freeze.json, gates.json and plan.json together aside (for example to "
        f"{runs}/attic/{stamp}/) and rerun; never once a held-out row exists."
    )


def bind_run(runs: Path, record: dict, letter: str, run_dir: Path) -> tuple[Path, str]:
    """The one check every runner makes before it writes a row: write (or resume) the program
    freeze with :func:`write_freeze`, then bind ``run_dir`` to it in ``freeze-binding.json``
    (letter, mode, fingerprint, revision, freeze path). A run directory already bound to a
    different fingerprint is refused for ``eval`` (a held-out shard is never resumed against
    another build) and rebound for ``dev``, keeping the old binding beside it. Returns the
    binding path and ``"bound"``, ``"resumed"`` or ``"rebound"``."""
    freeze, how = write_freeze(runs, record)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / BINDING
    entry = {**_invocation(record), "freeze": how}
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("fingerprint") == record["fingerprint"]:
            old.setdefault("invocations", []).append(entry)
            if not record["frozen"]:
                old["frozen"] = False
            write_atomic(path, json.dumps(old, indent=2) + "\n")
            return path, "resumed"
        if record["mode"] == "eval":
            raise FreezeError(
                f"{run_dir} is bound to fingerprint {str(old.get('fingerprint'))[:16]}, this "
                "build differs; a held-out run is never resumed against a different build"
            )
        path.rename(path.with_name(f"freeze-binding.{old.get('created_utc', 'old')}.json"))
        how_bound = "rebound"
    else:
        how_bound = "bound"
    write_atomic(
        path,
        json.dumps(
            {
                "schema": BINDING_SCHEMA,
                "experiment": letter,
                "mode": record["mode"],
                "fingerprint": record["fingerprint"],
                "git_revision": record["git_revision"],
                "frozen": record["frozen"],
                "freeze": str(freeze),
                "created_utc": record["created_utc"],
                "invocations": [entry],
            },
            indent=2,
        )
        + "\n",
    )
    return path, how_bound


def binding(run_dir: Path) -> dict | None:
    """The freeze binding of a run directory, or None."""
    try:
        return json.loads((Path(run_dir) / BINDING).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def analysis_binding(rows: Path, run_dir: Path | None = None, *, root: Path = REPO) -> dict:
    """What every summary and analysis records about its inputs (decision record, row 57): the
    sha256 of the rows file it was computed from, the freeze fingerprint its run directory is
    bound to (None when the directory is unbound) and the digest of the analysis code that
    computed it. The report reads an analysis whose record is missing or differs as
    unverified or stale, never as a result."""
    rows = Path(rows)
    b = binding(run_dir if run_dir is not None else rows.parent) or {}
    return {
        "rows_sha256": _sha(rows),
        "freeze_fingerprint": b.get("fingerprint"),
        "analysis_code_digest": analysis_code_digest(root),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("dev", "eval"), required=True)
    ap.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    ap.add_argument("--oal-bin", type=Path, default=None)
    ap.add_argument("--decision-record", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--bind", metavar="LETTER", default=None, help="bind a runner's run dir")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if (args.bind is None) != (args.run_dir is None):
        ap.error("--bind and --run-dir go together")
    try:
        rec = build_record(
            args.mode,
            oal_bin=args.oal_bin,
            allow_dirty=os.environ.get("OAL_ALLOW_DIRTY") == "1",
            decision_record=args.decision_record,
            workers=args.workers,
            runs=args.runs,
        )
        if args.bind:
            path, how = bind_run(args.runs, rec, args.bind, args.run_dir)
        else:
            path, how = write_freeze(args.runs, rec)
    except FreezeError as e:
        print(f"freeze refused: {e}", file=sys.stderr)
        return 2
    print(
        f"{how} {path}: commit {rec['git_revision'][:12]}, fingerprint {rec['fingerprint'][:16]}",
        file=sys.stderr if args.bind else sys.stdout,
    )
    if not rec["frozen"]:
        print("   not frozen: development run or dirty work tree", file=sys.stderr)
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import freeze as _module  # noqa: PLW0406

    sys.exit(_module.main())
