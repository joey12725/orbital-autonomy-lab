"""Entry gates G0-G6 of protocol OAL-CPU-01 (section 1.2), run on the frozen build.

    python -m oal.program.gates --mode eval [--runs runs/program] [--only G0,G1]

Each gate is the set of conformance and Python tests that demonstrate it. The result is
written to ``<runs>/gates.json`` (``gates-dev.json`` for development) with the commit, each
command, its exit status and its measured wall time. The report treats a gate as passed only
when its record says ``passed``; a missing or failed gate makes the evaluation of every
experiment that needs it **not run**.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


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


def run_gate(name: str, env: dict | None = None) -> dict:
    what, cmds = GATES[name]
    steps = []
    status = "passed"
    for cmd in cmds:
        cwd = REPO if cmd[0] == "cargo" else REPO / "python"
        t0 = time.monotonic()
        try:
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env, check=False)
            code, tail = r.returncode, (r.stdout + r.stderr).strip().splitlines()[-3:]
        except OSError as e:
            code, tail = 127, [str(e)]
        steps.append(
            {
                "command": " ".join(cmd),
                "exit": code,
                "wall_s": round(time.monotonic() - t0, 2),
                "tail": tail,
            }
        )
        if code != 0:
            status = "failed"
    return {"what": what, "status": status, "steps": steps}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("dev", "eval"), required=True)
    ap.add_argument("--runs", type=Path, default=REPO / "runs" / "program")
    ap.add_argument("--only", default=",".join(GATES))
    args = ap.parse_args(argv)
    names = [g.strip() for g in args.only.split(",") if g.strip()]
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    rev = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out = {
        "schema": "oal.program.gates/1",
        "mode": args.mode,
        "git_revision": rev,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gates": {},
        "evidence": "measured (wall times); pass/fail of the conformance suites",
    }
    for g in names:
        out["gates"][g] = run_gate(g, env)
        print(f"{g}: {out['gates'][g]['status']}", flush=True)
    for g in GATES:
        out["gates"].setdefault(g, {"what": GATES[g][0], "status": "not attempted", "steps": []})
    args.runs.mkdir(parents=True, exist_ok=True)
    path = args.runs / ("gates.json" if args.mode == "eval" else "gates-dev.json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")
    return 0 if all(out["gates"][g]["status"] == "passed" for g in names) else 1


if __name__ == "__main__":
    sys.exit(main())
