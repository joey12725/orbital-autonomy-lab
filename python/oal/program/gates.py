"""Entry gates G0-G6 of protocol OAL-CPU-01 (section 1.2), run on the frozen build.

    python -m oal.program.gates --mode eval [--runs runs/program] [--only G0,G1]

Each gate is the set of conformance and Python tests that demonstrate it. The result is
written to ``<runs>/gates.json`` (``gates-dev.json`` for development) with the commit, the
program freeze it ran under (its fingerprint), the SHA-256 of the native module the tests
loaded, each command, its exit status, the tests it skipped and its measured wall time. The
report treats a gate as passed only when its record says ``passed`` for the frozen build; a
missing or failed gate makes the evaluation of every experiment that needs it **not run**.

The gates run only under a program freeze record of this commit (``freeze.sh`` first) and
only with the native module that record holds (the private module ``program_native`` builds
from this tree, never one the interpreter happens to have): otherwise they refuse (exit 2).
A Python test that skips fails its gate, except the one documented skip (the mock
environment's own test, :data:`ALLOWED_SKIPS`), so a gate never passes without running its
tests. A completed evaluation record is final, pass or fail: a rerun for the same freeze is
refused. Only a run that crashed before writing its verdict runs again; it writes nothing and
exits 1. A crash is a test command killed by a signal; cargo reporting that rustc or a test
binary was killed from outside (SIGKILL, as the out-of-memory killer does, SIGTERM, SIGINT or
SIGHUP; :func:`cargo_killed`); pytest exiting 3 or 4 (internal or usage error) or 2 without a
collection error (interrupted); or an uncaught error. Skips are counted from pytest's
``SKIPPED [n]`` lines as well as its summary line, which ``-q`` twice (the gate's own and
pyproject's addopts) suppresses.

Exit status: 0 every gate run passed; 3 a gate failed (it blocks its studies, never retried);
2 refused before running anything; anything else an infrastructure failure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCHEMA = "oal.program.gates/2"
REFUSED, BLOCKED = 2, 3
# The one documented skip a gate accepts: the mock environment's own conformance test, which
# is not a gate test and skips where the mock is not under test.
ALLOWED_SKIPS = ("tests/test_env_mock.py",)


class GatesRefused(RuntimeError):
    """The gates may not run: no freeze record of this commit, another native module, or a
    final record for this freeze already written."""


def _cargo(*tests: str) -> list[str]:
    cmd = ["cargo", "test", "-q", "-p", "oal-conformance"]
    for t in tests:
        cmd += ["--test", t]
    return cmd


def _pytest(*files: str) -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files]


def _conformance(prefix: str) -> list[str]:
    d = REPO / "crates" / "oal-conformance" / "tests"
    return sorted(p.stem for p in d.glob(f"{prefix}*.rs"))


GATES: dict[str, tuple[str, list[list[str]]]] = {
    "G0": (
        "kernel: golden split counts, conservation, deterministic replay, isolation, capture",
        [
            _cargo(
                "golden",
                "split24",
                "conservation",
                "determinism",
                "isolation",
                "capture",
                "embedding",
            )
        ],
    ),
    "G1": (
        "randomized split: seeds differ, policy keeps exogenous disturbances, six rules",
        [_cargo("prereg_a", "families"), _pytest("tests/test_program_a.py")],
    ),
    "G2": (
        "incident: twelve cells, minute-25 evidence, generation rejection, reconciliation",
        [_cargo("job42", "endurance"), _pytest("tests/test_program_b_gaps.py")],
    ),
    "G3": (
        "native learners: BatchEnv imports, runs, returns applied actions, agrees with Rust",
        [_pytest("tests/test_native_engine.py", "tests/test_native_contract.py")],
    ),
    "G4": (
        "demonstrations: snapshot restore, observe, decision outcomes, reseeding, joins",
        [_pytest("tests/test_ranker_demos.py", "tests/test_native_learners.py")],
    ),
    "G5": (
        "mission: eclipse, thresholds, thermal, hysteresis, radio loads, 96-node binding",
        [
            _cargo("mission", *_conformance("power_"), *_conformance("thermal_")),
            _pytest("tests/test_program_e_mission.py"),
        ],
    ),
    "G6": (
        "rental preparation: dataset validation, CPU exact resume, manifest, rehearsal",
        [
            _pytest(
                *sorted(f"tests/{p.name}" for p in (REPO / "python/tests").glob("test_qwen_*.py"))
            )
        ],
    ),
}


def pytest_skips(output: str) -> dict:
    """Skipped tests in a pytest run's ``-rs`` report: the total, the ones the gate accepts
    (:data:`ALLOWED_SKIPS`) and each skip line. The total is the larger of the summary line's
    count and the sum of the ``SKIPPED [n]`` lines: run from python/, a gate's ``-q`` and
    pyproject's ``addopts = "-q"`` make ``-qq``, which prints no summary line at all, while the
    ``-rs`` lines are always printed."""
    summary = 0
    m = re.findall(r"(\d+) skipped", output.strip().splitlines()[-1] if output.strip() else "")
    if m:
        summary = int(m[-1])
    lines = [x for x in output.splitlines() if x.startswith("SKIPPED [")]
    listed = allowed = 0
    for x in lines:
        hit = re.match(r"SKIPPED \[(\d+)\] (\S+?)(?::\d+)?:", x)
        n = int(hit.group(1)) if hit else 1
        listed += n
        if hit and any(hit.group(2).endswith(a) for a in ALLOWED_SKIPS):
            allowed += n
    return {"skipped": max(summary, listed), "allowed": allowed, "lines": lines[:20]}


# Signals that end a process from outside (the out-of-memory killer, an operator, a launcher),
# not a defect of the code under test: cargo's report of rustc or a test binary ended by one
# of these is a crash, not a verdict. Faults of the code itself (SIGSEGV, SIGABRT, ...) fail.
EXTERNAL_SIGNALS = {1, 2, 9, 15}


def cargo_killed(output: str) -> int | None:
    """The external signal that killed rustc or a test binary, from cargo's ``(signal: N, ...)``
    report (cargo itself then exits 101), or None."""
    for m in re.finditer(r"\(signal: (\d+)", output):
        if int(m.group(1)) in EXTERNAL_SIGNALS:
            return int(m.group(1))
    return None


def pytest_crashed(code: int, output: str) -> bool:
    """pytest's own infrastructure exits: 3 internal error, 4 usage error, and 2 (interrupted)
    unless the interruption was a collection error, which is a failure of the tests."""
    if code in (3, 4):
        return True
    return code == 2 and not re.search(r"errors? during collection|ERROR collecting", output)


def run_gate(name: str, env: dict | None = None, gates: dict | None = None) -> dict:
    """Run one gate's commands. ``status`` is ``passed`` only when every command exits 0 and no
    Python test skipped (other than :data:`ALLOWED_SKIPS`); ``crashed`` when a command was
    killed by a signal, cargo reports rustc or a test binary killed from outside
    (:func:`cargo_killed`) or pytest itself failed (:func:`pytest_crashed`): an infrastructure
    failure, no verdict."""
    what, cmds = (gates or GATES)[name]
    steps = []
    status = "passed"
    for cmd in cmds:
        is_pytest = cmd[1:3] == ["-m", "pytest"]
        if is_pytest and "-rs" not in cmd:
            cmd = [*cmd[:3], "-rs", *cmd[3:]]
        cwd = REPO if cmd[0] == "cargo" else REPO / "python"
        t0 = time.monotonic()
        skips = None
        try:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, check=False)
            out = r.stdout + r.stderr
            code, tail = r.returncode, out.strip().splitlines()[-3:]
            if is_pytest:
                skips = pytest_skips(r.stdout)
            killed = (cmd[0] == "cargo" and code != 0 and cargo_killed(out) is not None) or (
                is_pytest and pytest_crashed(code, out)
            )
        except OSError as e:
            code, tail, killed = 127, [str(e)], False
        step = {
            "command": " ".join(cmd),
            "exit": code,
            "wall_s": round(time.monotonic() - t0, 2),
            "tail": tail,
        }
        if skips is not None:
            step["skips"] = skips
        steps.append(step)
        if code < 0 or killed:
            status = "crashed"
            break
        if code != 0:
            status = "failed"
        elif skips and skips["skipped"] > skips["allowed"]:
            status = "failed"
            step["failed_because"] = (
                f"{skips['skipped'] - skips['allowed']} test(s) skipped: a gate passes only "
                "when its tests ran"
            )
    return {"what": what, "status": status, "steps": steps}


def gates_path(runs: Path, mode: str) -> Path:
    return runs / ("gates.json" if mode == "eval" else "gates-dev.json")


def freeze_record(runs: Path, mode: str) -> dict:
    """The program freeze record the gates run under, checked against this commit and the
    native module this interpreter loads (the private module of the frozen build)."""
    from oal.program import freeze as fz

    path = fz.freeze_path(runs, mode)
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise GatesRefused(
            f"no program freeze record at {path} ({type(e).__name__}): run "
            f"experiments/program/freeze.sh {mode} first"
        ) from e
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    if rec.get("git_revision") != head:
        raise GatesRefused(
            f"{path} records commit {str(rec.get('git_revision'))[:12]}, not HEAD {head[:12]}: "
            f"run experiments/program/freeze.sh {mode} on this commit"
        )
    native = fz.native_module()
    want = rec.get("native_module_sha256")
    if not native.get("available") or not native.get("sha256"):
        raise GatesRefused(
            "the gates run with the private native module of this tree and oal_engine is not "
            f"importable ({native.get('reason')}): run them through run_all.sh, which builds it "
            "(program_native)"
        )
    if not want or native["sha256"] != want:
        raise GatesRefused(
            f"the native module loaded here ({native['sha256'][:16]}, {native.get('path')}) is "
            f"not the one the freeze record holds ({str(want)[:16]}): run the gates through "
            "run_all.sh, which builds the private module of this tree"
        )
    return {
        "path": str(path),
        "fingerprint": rec.get("fingerprint"),
        "native": native,
        "git_revision": head,
    }


def final_record(path: Path, fingerprint: str | None) -> dict | None:
    """The completed gates record of this freeze, if one exists: final, pass or fail."""
    try:
        old = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if old.get("complete") is True and old.get("freeze_fingerprint") == fingerprint:
        return old
    return None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("dev", "eval"), required=True)
    ap.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    ap.add_argument("--only", default="", help="development only: comma-separated gates")
    args = ap.parse_args(argv)
    names = [g.strip() for g in (args.only or ",".join(GATES)).split(",") if g.strip()]
    unknown = [g for g in names if g not in GATES]
    path = gates_path(args.runs, args.mode)
    try:
        if unknown:
            raise GatesRefused(f"unknown gate(s) {', '.join(unknown)}")
        if args.mode == "eval" and args.only:
            raise GatesRefused("the evaluation gates are G0-G6 together; --only is development")
        fr = freeze_record(args.runs, args.mode)
        old = final_record(path, fr["fingerprint"])
        if old is not None and args.mode == "eval":
            verdict = {g: v.get("status") for g, v in (old.get("gates") or {}).items()}
            raise GatesRefused(
                f"{path} is the completed gates record of this freeze and is final, pass or "
                f"fail ({verdict}); a held-out program never reruns its entry gates"
            )
    except GatesRefused as e:
        print(f"gates refused: {e}", file=sys.stderr)
        return REFUSED
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    out = {
        "schema": SCHEMA,
        "mode": args.mode,
        "git_revision": fr["git_revision"],
        "freeze": fr["path"],
        "freeze_fingerprint": fr["fingerprint"],
        "native_module_sha256": fr["native"]["sha256"],
        "native_module_path": fr["native"].get("path"),
        "python": sys.executable,
        "allowed_skips": list(ALLOWED_SKIPS),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gates": {},
        "evidence": "measured (wall times); pass/fail of the conformance suites",
    }
    for g in names:
        out["gates"][g] = run_gate(g, env)
        print(f"{g}: {out['gates'][g]['status']}", flush=True)
        if out["gates"][g]["status"] == "crashed":
            print(
                f"gates: {g} crashed (a test command, rustc or a test binary was killed "
                "from outside, or pytest itself failed): no verdict is written; rerun the gates",
                file=sys.stderr,
            )
            return 1
    for g in GATES:
        out["gates"].setdefault(g, {"what": GATES[g][0], "status": "not attempted", "steps": []})
    out["complete"] = True
    args.runs.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")
    return 0 if all(out["gates"][g]["status"] == "passed" for g in names) else BLOCKED


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import gates as _module  # noqa: PLW0406

    sys.exit(_module.main())
