"""End-to-end rehearsal of jobs/lambda/launch.sh against the mock API.

Runs the real launch script with --rehearsal: manifest verification, the
fail-closed preflight (including the watchdog self-test and online checks
against the mock), the budget plan, watchdog armed before launch, mock launch,
the on-instance run_job.sh in a local directory with the tiny model, periodic
export, terminate and confirm. The failure tests cover a launch request that
fails on the client side while the provider still creates the instance, and
the launching terminal being hung up or terminated mid-run. No real provider
API is contacted.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime

import pytest
from qwen_helpers import LAMBDA_DIR, REPO, lambda_module

KEY = "rehearsal-key-not-a-secret"
mock_mod = lambda_module("mock_lambda")


@pytest.fixture(scope="module")
def frozen_inputs(tmp_path_factory):
    from oal.qwen.dryrun import prepare_inputs

    tmp = tmp_path_factory.mktemp("rehearsal-inputs")
    paths = prepare_inputs(tmp / "inputs", total_updates=4)
    manifest = tmp / "manifest.json"
    out = subprocess.run(
        ["python3", str(LAMBDA_DIR / "freeze.py"), "write", "--config", str(paths["config"]),
         "--data", str(paths["data"]), "--out", str(manifest), "--rehearsal"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    return paths, manifest


def write_rental(tmp_path, paths, api_base: str, **over) -> object:
    rental = json.loads((LAMBDA_DIR / "rental.example.json").read_text())
    rental.update(
        {
            "config": str(paths["config"]),
            "region": "us-test-1",
            "ssh_key_name": "rehearsal",
            "api_base": api_base,
            "export_dir": str(tmp_path / "runs"),
            "min_training_minutes": 1,
            "quote": {
                "rate_usd_per_hour": "1.09",
                "quoted_at_utc": datetime.now(UTC).isoformat(),
                "source": "mock",
            },
            "tax_rate": "0.08",
            # Leaves $0.20 of the $20 compute ceiling: an 11-minute plan.
            "prior_spend": {"compute_usd": "19.80", "all_in_usd": "21.40", "includes_runs": []},
            "reserves_minutes": {"startup": 1, "export": 1, "teardown": 2},
        }
    )
    rental.update(over)
    path = tmp_path / "rental.json"
    path.write_text(json.dumps(rental))
    return path


def launch_cmd(rental_path, manifest) -> list[str]:
    return ["bash", str(LAMBDA_DIR / "launch.sh"), str(rental_path), str(manifest), "--rehearsal"]


def launch_env(**extra: str) -> dict:
    # The rehearsal's CPU interpreter is the one running the tests (a worktree has no venv).
    env = {"OAL_PYTHON": sys.executable, **extra}
    return dict(os.environ, LAMBDA_API_KEY=KEY, OAL_REHEARSAL_EXPORT_EVERY="2", **env)


def only_run_dir(tmp_path):
    (run_dir,) = list((tmp_path / "runs").glob("oal-*"))
    return run_dir


def ledger(tmp_path) -> list[dict]:
    path = tmp_path / "runs" / "ledger.jsonl"
    return [json.loads(ln) for ln in path.read_text().splitlines()]


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_rehearsal_job(run_dir) -> None:
    """The rehearsal 'instance' job runs in its own session; stop it after a test."""
    pid_file = run_dir / "instance" / "out" / "run_job.pid"
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_launch_rehearsal_end_to_end(tmp_path, frozen_inputs):
    paths, manifest = frozen_inputs
    with mock_mod.MockLambda(KEY) as mock:
        rental_path = write_rental(tmp_path, paths, mock.url)
        t0 = time.time()
        proc = subprocess.run(
            launch_cmd(rental_path, manifest), cwd=REPO, env=launch_env(),
            capture_output=True, text=True, timeout=240, check=False,
        )  # fmt: skip
        elapsed = time.time() - t0
        snap = mock.state.snapshot()

    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]
    run_dir = only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    plan = json.loads((run_dir / "plan.json").read_text())
    assert summary["termination_confirmed"] is True
    assert plan["max_billable_minutes"] == 11 and plan["binding_limit"] == "compute_ceiling"
    assert plan["minutes"]["training"] == 7

    (inst,) = snap["instances"].values()
    assert inst["status"] == "terminated" and inst["name"] == run_dir.name
    assert summary["instances"] == [inst["id"]]
    assert (run_dir / "watchdog" / "instance_ids").read_text().split() == [inst["id"]]
    assert all(r["authorized"] for r in snap["requests"])
    launch_t = next(r["t"] for r in snap["requests"] if r["path"].endswith("/launch"))
    wd_events = [
        json.loads(ln) for ln in (run_dir / "watchdog" / "watchdog.log").read_text().splitlines()
    ]
    assert wd_events[0]["msg"] == "phase armed" and wd_events[0]["t"] < launch_t

    entries = ledger(tmp_path)
    assert [(e["run"], e["event"]) for e in entries] == [
        (run_dir.name, "planned"),
        (run_dir.name, "finished"),
    ]
    assert entries[0]["rehearsal"] is True and entries[0]["unix"] < launch_t
    assert entries[0]["compute_usd"] == plan["projected_usd"]["this_rental_compute"]
    assert float(entries[1]["compute_usd"]) <= float(entries[0]["compute_usd"])

    export = run_dir / "export"
    assert json.loads((export / "JOB_DONE").read_text())["status"] == "complete"
    done = json.loads((export / "seed-0" / "DONE.json").read_text())
    assert (
        export / "seed-0" / done["final_checkpoint"] / "adapter" / "adapter_model.safetensors"
    ).exists()
    assert json.loads((export / "seed-0" / "eval-dev.json").read_text())["decisions"] > 0
    assert json.loads((export / "eval-dev-untuned.json").read_text())["adapter"] is None
    assert elapsed < 240


def test_failed_launch_whose_instance_appears_later_keeps_the_watchdog(tmp_path, frozen_inputs):
    """The launch request fails, but the provider creates the instance after the grace period.

    launch.sh must not report termination as confirmed and must not stop the
    watchdog; the watchdog then terminates the late instance at its deadline.
    """
    paths, manifest = frozen_inputs
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.ghost_launch_after_s = 5.0
        rental_path = write_rental(tmp_path, paths, mock.url)
        env = launch_env(OAL_REHEARSAL_GRACE_S="1", OAL_REHEARSAL_WATCHDOG_FIRE_S="20")
        proc = subprocess.run(
            launch_cmd(rental_path, manifest), cwd=REPO, env=env,
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        run_dir = only_run_dir(tmp_path)
        wd_state = json.loads((run_dir / "watchdog" / "watchdog.json").read_text())
        alive_after_launch_sh = pid_alive(wd_state["pid"])
        give_up = time.time() + 90
        while time.time() < give_up and pid_alive(wd_state["pid"]):
            time.sleep(0.5)
        snap = mock.state.snapshot()
        wd_final = json.loads((run_dir / "watchdog" / "watchdog.json").read_text())

    out = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode != 0, out
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["termination_confirmed"] is False and summary["watchdog_left_armed"] is True
    assert "watchdog stays armed" in proc.stdout
    assert alive_after_launch_sh, out
    (inst,) = snap["instances"].values()
    assert inst["name"] == run_dir.name and inst["status"] == "terminated"
    assert inst["_terminate_requested_unix"] >= wd_state["deadline_unix"]
    assert wd_final["phase"] == "terminated"
    assert [e["event"] for e in ledger(tmp_path)] == ["planned", "finished"]


def test_launch_timeout_with_a_late_instance_is_caught_by_terminate_confirm(
    tmp_path, frozen_inputs
):
    """The client times out, the provider creates the instance a little later."""
    paths, manifest = frozen_inputs
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.launch_delay_s = 3.0
        rental_path = write_rental(tmp_path, paths, mock.url)
        env = launch_env(OAL_REHEARSAL_API_TIMEOUT="1", OAL_REHEARSAL_GRACE_S="15")
        proc = subprocess.run(
            launch_cmd(rental_path, manifest), cwd=REPO, env=env,
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        snap = mock.state.snapshot()

    out = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode != 0, out
    run_dir = only_run_dir(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    (inst,) = snap["instances"].values()
    assert inst["status"] == "terminated", out
    assert summary["termination_confirmed"] is True and summary["instances"] == [inst["id"]]


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGTERM])
def test_hangup_or_terminate_mid_run_still_terminates(tmp_path, frozen_inputs, sig):
    """Closing the terminal signals launch.sh's whole process group, its log tee included."""
    paths, manifest = frozen_inputs
    with mock_mod.MockLambda(KEY) as mock:
        rental_path = write_rental(tmp_path, paths, mock.url)
        proc = subprocess.Popen(
            launch_cmd(rental_path, manifest), cwd=REPO, env=launch_env(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )  # fmt: skip
        try:
            give_up = time.time() + 120
            log = None
            while time.time() < give_up and proc.poll() is None:
                logs = list((tmp_path / "runs").glob("oal-*/launch.log"))
                if logs and "7/8 export loop" in logs[0].read_text():
                    log = logs[0]
                    break
                time.sleep(0.2)
            assert log is not None, "launch.sh never reached the export loop"
            os.killpg(proc.pid, sig)
            out, _ = proc.communicate(timeout=120)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        snap = mock.state.snapshot()
    run_dir = only_run_dir(tmp_path)
    stop_rehearsal_job(run_dir)
    assert proc.returncode != 0
    summary_path = run_dir / "summary.json"
    assert summary_path.exists(), (run_dir / "launch.log").read_text()[-3000:] + out[-3000:]
    summary = json.loads(summary_path.read_text())
    (inst,) = snap["instances"].values()
    assert summary["termination_confirmed"] is True and inst["status"] == "terminated"
    assert "termination confirmed" in (run_dir / "launch.log").read_text()


def test_rehearsal_refuses_a_non_loopback_api_base(tmp_path, frozen_inputs):
    paths, manifest = frozen_inputs
    # .invalid never resolves, so nothing can be contacted even if the check were missing.
    rental_path = write_rental(tmp_path, paths, "https://cloud.example.invalid/api/v1")
    proc = subprocess.run(
        launch_cmd(rental_path, manifest), cwd=REPO, env=launch_env(),
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert proc.returncode != 0
    assert "loopback" in proc.stdout + proc.stderr
    run_dir = only_run_dir(tmp_path)
    assert not (run_dir / "preflight.json").exists()
    assert not (run_dir / "watchdog" / "watchdog.json").exists()
