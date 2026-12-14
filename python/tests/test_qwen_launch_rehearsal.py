"""End-to-end rehearsal of jobs/lambda/launch.sh against the mock API.

Runs the real launch script with --rehearsal: manifest verification, the
fail-closed preflight (including the watchdog self-test and online checks
against the mock), the budget plan, watchdog armed before launch, mock launch,
the on-instance run_job.sh in a local directory with the tiny model, periodic
export, terminate and confirm. No real provider API is contacted.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import UTC, datetime

from qwen_helpers import LAMBDA_DIR, REPO, lambda_module

KEY = "rehearsal-key-not-a-secret"


def test_launch_rehearsal_end_to_end(tmp_path):
    from oal.qwen.dryrun import prepare_inputs

    mock_mod = lambda_module("mock_lambda")
    paths = prepare_inputs(tmp_path / "inputs", total_updates=4)
    manifest = tmp_path / "manifest.json"
    out = subprocess.run(
        ["python3", str(LAMBDA_DIR / "freeze.py"), "write", "--config", str(paths["config"]),
         "--data", str(paths["data"]), "--out", str(manifest), "--rehearsal"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr

    with mock_mod.MockLambda(KEY) as mock:
        rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
        rental.update(
            {
                "config": str(paths["config"]),
                "region": "us-test-1",
                "ssh_key_name": "rehearsal",
                "api_base": mock.url,
                "export_dir": str(tmp_path / "runs"),
                "min_training_minutes": 1,
                "quote": {
                    "rate_usd_per_hour": "1.09",
                    "quoted_at_utc": datetime.now(UTC).isoformat(),
                    "source": "mock",
                },
                "tax_rate": "0.08",
                # Leaves $0.20 of the $20 compute ceiling: an 11-minute plan.
                "prior_spend": {"compute_usd": "19.80", "all_in_usd": "21.40"},
                "reserves_minutes": {"startup": 1, "export": 1, "teardown": 2},
            }
        )
        rental_path = tmp_path / "rental.json"
        rental_path.write_text(json.dumps(rental))
        env = dict(os.environ, LAMBDA_API_KEY=KEY, OAL_REHEARSAL_EXPORT_EVERY="2")
        t0 = time.time()
        proc = subprocess.run(
            ["bash", str(LAMBDA_DIR / "launch.sh"), str(rental_path), str(manifest), "--rehearsal"],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=240, check=False,
        )  # fmt: skip
        elapsed = time.time() - t0
        snap = mock.state.snapshot()

    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    (run_dir,) = list((tmp_path / "runs").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())
    plan = json.loads((run_dir / "plan.json").read_text())
    assert summary["termination_confirmed"] is True
    assert plan["max_billable_minutes"] == 11 and plan["binding_limit"] == "compute_ceiling"
    assert plan["minutes"]["training"] == 7

    (inst,) = snap["instances"].values()
    assert inst["status"] == "terminated" and inst["name"] == run_dir.name
    assert all(r["authorized"] for r in snap["requests"])
    launch_t = next(r["t"] for r in snap["requests"] if r["path"].endswith("/launch"))
    wd_events = [
        json.loads(ln) for ln in (run_dir / "watchdog" / "watchdog.log").read_text().splitlines()
    ]
    assert wd_events[0]["msg"] == "phase armed" and wd_events[0]["t"] < launch_t

    export = run_dir / "export"
    assert json.loads((export / "JOB_DONE").read_text())["status"] == "complete"
    done = json.loads((export / "seed-0" / "DONE.json").read_text())
    assert (
        export / "seed-0" / done["final_checkpoint"] / "adapter" / "adapter_model.safetensors"
    ).exists()
    assert json.loads((export / "seed-0" / "eval-dev.json").read_text())["decisions"] > 0
    assert json.loads((export / "eval-dev-untuned.json").read_text())["adapter"] is None
    assert elapsed < 240
