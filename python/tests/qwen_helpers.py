"""Shared helpers for the qwen and launch-kit tests (not a test module)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAMBDA_DIR = REPO / "jobs" / "lambda"
# Environment for the launch kit in rehearsal that keeps these tests independent of the host
# (jobs/lambda/launch.sh documents both): the stand-in instance runs this interpreter, not the
# checkout's own python/.venv (a git worktree has none), and the preflight's export check sees a
# fixed free space instead of whatever the machine's temporary disk has left. A real launch
# ignores both.
REHEARSAL_HOST_ENV = {
    "OAL_PYTHON": sys.executable,
    "OAL_REHEARSAL_EXPORT_FREE_BYTES": str(64 * 1024**3),
}
FIXTURES = REPO / "crates" / "oal-contract" / "fixtures" / "records"
# A real engine record (record schema 1): job 42 at minute 25 of the split24 scenario.
EXAMPLE_RECORD = json.loads((FIXTURES / "job42_minute25.json").read_text())


def fixture_records() -> dict[str, dict]:
    return {
        p.stem: json.loads(p.read_text())
        for p in sorted(FIXTURES.glob("*.json"))
        if not p.name.endswith(".tensors.json")
    }


def example_record() -> dict:
    return json.loads(json.dumps(EXAMPLE_RECORD))


def lambda_module(name: str):
    """Import a stdlib-only script from jobs/lambda (not a package: `lambda` is a keyword)."""
    if str(LAMBDA_DIR) not in sys.path:
        sys.path.insert(0, str(LAMBDA_DIR))
    # Registered under the plain name the scripts use for each other (`from lambda_api
    # import ...`), so exception classes are shared between test and script code.
    key = name
    path = LAMBDA_DIR / f"{name}.py"
    mod = sys.modules.get(key)
    if mod is not None and getattr(mod, "__file__", None) == str(path):
        return mod
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def demo_row(parent: str = "p1", decision: int = 0, **over) -> dict:
    row = {
        "schema": 1,
        "parent": parent,
        "episode": 0,
        "decision": decision,
        "local": example_record(),
        "target": 1,
        "teacher": "rule/earliest-feasible",
        "weight": 1.0,
    }
    row.update(over)
    return row
