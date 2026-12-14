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
EXAMPLE_RECORD = {
    "schema": "oal.record/1", "kind": "placement", "trigger": "peer_advert",
    "now_us": 1500000000, "due_us": 1500000000,
    "own": {"mode": "limited", "generation": 18, "workers": 1, "busy": 0, "queue": 0,
            "backlog_us": 0, "service_us": None, "throttle_ppm": 1000000, "soc_ppm": 812000,
            "reserve_ppm": 200000, "temp_mk": 301500, "hot_mk": 330000, "terminals_free": 1,
            "staged": 0},
    "job": {"alias": 0, "value_milli": 1000, "deadline_us": 7230000000, "input_bytes": 5000000,
            "result_bytes": 1000000, "work_us": 4200000000, "held_us": 900000000, "copies": 1},
    "attempts": [{"peer": 0, "sent_us": 900000000, "state": "unknown", "evidence_us": None}],
    "peers": [
        {"alias": 0, "link": "up", "rate_bps": 8000000, "advert": None, "heard_us": 1200000000},
        {"alias": 1, "link": "up", "rate_bps": 8000000,
         "advert": {"sampled_us": 1498000000, "received_us": 1500000000, "spare": 1, "queue": 0,
                    "backlog_us": 0, "service_us": 4200000000, "ground_eta_us": None},
         "heard_us": 1500000000}],
    "contacts": [{"via": "self", "open_us": 7200000000, "close_us": 7230000000,
                  "bytes": 30000000, "sampled_us": 0}],
    "history": [{"at_us": 900000000, "kind": "input_sent", "peer": 0, "job": 0}],
    "menu": [{"id": 0, "action": "query", "peer": 0},
             {"id": 1, "action": "offer", "peer": 1, "dup": True,
              "est": {"staged_us": 6060000000, "slack_us": 1140000000}},
             {"id": 2, "action": "defer"}],
}  # fmt: skip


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
