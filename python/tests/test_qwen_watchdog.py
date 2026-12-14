"""Watchdog and API client against the local mock API. The real Lambda API is never called."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest
from qwen_helpers import LAMBDA_DIR, lambda_module

api_mod = lambda_module("lambda_api")
mock_mod = lambda_module("mock_lambda")
wd_mod = lambda_module("watchdog")
KEY = "unit-test-key-not-a-secret"


def make_dog(mock, tmp_path, **kw):
    api = api_mod.LambdaAPI(mock.url, KEY)
    args = {
        "state_dir": tmp_path / "wd",
        "poll_s": 0.05,
        "confirm_timeout_s": 10.0,
        "retry_s": 0.05,
    }
    args.update(kw)
    return wd_mod.Watchdog(api, **args)


def posts(mock):
    return [r for r in mock.state.snapshot()["requests"] if r["method"] == "POST"]


def test_fires_at_deadline_and_confirms_termination(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.terminate_polls = 3
        inst = mock.state.add_instance("job-a")
        other = mock.state.add_instance("someone-else")
        deadline = time.time() + 0.6
        rc = make_dog(mock, tmp_path, deadline_unix=deadline, instance_name="job-a").run()
        snap = mock.state.snapshot()
    assert rc == wd_mod.EXIT_CONFIRMED
    assert snap["instances"][inst["id"]]["status"] == "terminated"
    assert snap["instances"][other["id"]]["status"] == "active"
    assert snap["instances"][inst["id"]]["_terminate_requested_unix"] >= deadline
    state = json.loads((tmp_path / "wd" / "watchdog.json").read_text())
    assert state["phase"] == "terminated"
    log = (tmp_path / "wd" / "watchdog.log").read_text() + json.dumps(state)
    assert KEY not in log


def test_retries_transient_failures(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.fail_terminate = 2
        inst = mock.state.add_instance("job-b")
        rc = make_dog(mock, tmp_path, deadline_unix=time.time() + 0.1, instance_id=inst["id"]).run()
        n_posts = len(posts(mock))
        status = mock.state.snapshot()["instances"][inst["id"]]["status"]
    assert rc == wd_mod.EXIT_CONFIRMED and status == "terminated" and n_posts == 3


def test_dry_run_sends_no_terminate(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-c")
        dog = make_dog(
            mock, tmp_path, deadline_unix=time.time() + 0.1, instance_name="job-c", dry_run=True
        )
        rc = dog.run()
        assert posts(mock) == []
        assert mock.state.snapshot()["instances"][inst["id"]]["status"] == "active"
    assert rc == wd_mod.EXIT_CONFIRMED
    assert json.loads((tmp_path / "wd" / "watchdog.json").read_text())["phase"] == "dry_run_fired"


def test_armed_by_name_before_launch_covers_the_later_instance(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        dog = make_dog(mock, tmp_path, deadline_unix=time.time() + 0.8, instance_name="job-d")
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("rc", dog.run()))
        t.start()
        time.sleep(0.2)
        api = api_mod.LambdaAPI(mock.url, KEY)
        (iid,) = api.launch(
            region="us-test-1", instance_type="gpu_1x_a6000", ssh_key_names=["k"], name="job-d"
        )
        t.join(timeout=15)
        status = mock.state.snapshot()["instances"][iid]["status"]
    assert result["rc"] == wd_mod.EXIT_CONFIRMED and status == "terminated"


def test_exits_early_when_instance_already_terminated(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-e")
        dog = make_dog(mock, tmp_path, deadline_unix=time.time() + 60, instance_name="job-e")
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("rc", dog.run()))
        t.start()
        time.sleep(0.3)
        api = api_mod.LambdaAPI(mock.url, KEY)
        confirm = api_mod.terminate_and_confirm(
            api, name="job-e", instance_id=None, timeout_s=10, poll_s=0.05
        )
        t.join(timeout=10)
        n_posts = len(posts(mock))
    assert confirm["confirmed"] and confirm["instances"] == [inst["id"]]
    assert result["rc"] == wd_mod.EXIT_CONFIRMED and n_posts == 1


def test_unconfirmed_termination_raises_alert(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.fail_terminate = 10_000
        mock.state.add_instance("job-f")
        rc = make_dog(
            mock, tmp_path, deadline_unix=time.time(), instance_name="job-f", confirm_timeout_s=1.5
        ).run()
    assert rc == wd_mod.EXIT_UNCONFIRMED
    assert (tmp_path / "wd" / "ALERT").exists()


def test_cli_arm_reads_key_from_environment_only(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-g")
        base = [sys.executable, str(LAMBDA_DIR / "watchdog.py"), "arm", "--api-base", mock.url,
                "--instance-name", "job-g", "--state-dir", str(tmp_path / "wd"),
                "--poll-seconds", "0.1", "--deadline-unix", f"{time.time() + 0.5:.3f}"]  # fmt: skip
        env = {k: v for k, v in os.environ.items() if k != "LAMBDA_API_KEY"}

        def arm(key):
            e = env if key is None else {**env, "LAMBDA_API_KEY": key}
            return subprocess.run(
                base, env=e, capture_output=True, text=True, timeout=30, check=False
            )

        missing, wrong, ok = arm(None), arm("wrong"), arm(KEY)
        status = mock.state.snapshot()["instances"][inst["id"]]["status"]
    assert missing.returncode == wd_mod.EXIT_USAGE and "LAMBDA_API_KEY" in missing.stderr
    assert wrong.returncode == wd_mod.EXIT_USAGE
    assert ok.returncode == wd_mod.EXIT_CONFIRMED and status == "terminated"


def test_client_refuses_cleartext_remote_base_and_persistent_volumes():
    with pytest.raises(ValueError):
        api_mod.LambdaAPI("http://cloud.example.com/api/v1", KEY)
    api_mod.LambdaAPI("http://127.0.0.1:9/api/v1", KEY)
    client = api_mod.LambdaAPI("https://cloud.example.com/api/v1", KEY)
    assert KEY not in repr(client)
    with pytest.raises(ValueError, match="persistent"):
        client.launch(
            region="r", instance_type="t", ssh_key_names=["k"], name="n", file_system_names=["v"]
        )


def test_price_quote_and_listing(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        api = api_mod.LambdaAPI(mock.url, KEY, auth="bearer")
        assert api.price_cents_per_hour("gpu_1x_a6000") == 109
        assert api.list_instances() == []
        assert api.get_instance("missing") is None


def test_cli_list_and_quote_against_mock():
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.add_instance("job-h")
        env = {**os.environ, "LAMBDA_API_KEY": KEY}
        cli = [sys.executable, str(LAMBDA_DIR / "lambda_api.py"), "--api-base", mock.url]

        def run(*args):
            return subprocess.run(
                [*cli, *args], env=env, capture_output=True, text=True, timeout=30, check=True
            ).stdout

        listed = json.loads(run("list"))
        quote = json.loads(run("quote", "--instance-type", "gpu_1x_a100"))
    assert [(i["name"], i["status"]) for i in listed] == [("job-h", "active")]
    assert quote["rate_usd_per_hour"] == "1.99"


# --- failure paths: listings that lie, names that never match, late instances -------


@pytest.mark.parametrize("fault", ["empty_listings", "dataless_listings"])
def test_one_bad_listing_does_not_end_the_watch(tmp_path, fault):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-i")
        deadline = time.time() + 1.5
        dog = make_dog(mock, tmp_path, deadline_unix=deadline, instance_name="job-i")
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("rc", dog.run()))
        t.start()
        time.sleep(0.4)  # the watchdog has seen the instance by now
        setattr(mock.state, fault, 1)
        t.join(timeout=15)
        snap = mock.state.snapshot()["instances"][inst["id"]]
    assert result["rc"] == wd_mod.EXIT_CONFIRMED
    assert snap["status"] == "terminated" and snap["_terminate_requested_unix"] >= deadline


@pytest.mark.parametrize("fault", ["empty_listings", "dataless_listings"])
def test_terminate_confirm_survives_one_bad_listing(fault):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-j")
        setattr(mock.state, fault, 1)
        api = api_mod.LambdaAPI(mock.url, KEY)
        result = api_mod.terminate_and_confirm(
            api, name="job-j", instance_id=None, timeout_s=10, poll_s=0.05
        )
        status = mock.state.snapshot()["instances"][inst["id"]]["status"]
    assert result["confirmed"] and result["instances"] == [inst["id"]]
    assert status == "terminated"


def test_listing_without_data_is_an_error_not_an_empty_account():
    with mock_mod.MockLambda(KEY) as mock:
        mock.state.dataless_listings = 1
        api = api_mod.LambdaAPI(mock.url, KEY)
        with pytest.raises(api_mod.ApiError, match="data"):
            api.list_instances()


def test_fire_without_ever_seeing_the_target_is_unconfirmed(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-k-renamed-by-provider")
        rc = make_dog(
            mock, tmp_path, deadline_unix=time.time() + 0.2, instance_name="job-k",
            confirm_timeout_s=1.0,
        ).run()  # fmt: skip
        status = mock.state.snapshot()["instances"][inst["id"]]["status"]
    state = json.loads((tmp_path / "wd" / "watchdog.json").read_text())
    assert rc == wd_mod.EXIT_UNCONFIRMED and state["phase"] == "unconfirmed"
    assert (tmp_path / "wd" / "ALERT").exists() and status == "active"


def test_announced_instance_id_covers_an_instance_whose_name_differs(tmp_path):
    with mock_mod.MockLambda(KEY) as mock:
        inst = mock.state.add_instance("job-l-renamed-by-provider")
        (tmp_path / "wd").mkdir()
        (tmp_path / "wd" / wd_mod.ANNOUNCED_IDS).write_text(inst["id"] + "\n")
        rc = make_dog(mock, tmp_path, deadline_unix=time.time() + 0.3, instance_name="job-l").run()
        status = mock.state.snapshot()["instances"][inst["id"]]["status"]
    assert rc == wd_mod.EXIT_CONFIRMED and status == "terminated"


def test_terminate_confirm_waits_for_an_instance_that_appears_late():
    with mock_mod.MockLambda(KEY) as mock:
        late = threading.Timer(0.6, mock.state.add_instance, ("job-m",))
        late.start()
        api = api_mod.LambdaAPI(mock.url, KEY)
        result = api_mod.terminate_and_confirm(
            api, name="job-m", instance_id=None, timeout_s=10, poll_s=0.05, grace_s=3
        )
        (inst,) = mock.state.snapshot()["instances"].values()
    assert result["confirmed"] and result["instances"] == [inst["id"]]
    assert inst["status"] == "terminated"


def test_terminate_confirm_never_confirms_what_it_never_saw():
    with mock_mod.MockLambda(KEY) as mock:
        api = api_mod.LambdaAPI(mock.url, KEY)
        result = api_mod.terminate_and_confirm(
            api, name="job-n", instance_id="mock-9999", timeout_s=5, poll_s=0.05, grace_s=0.3
        )
        env = {**os.environ, "LAMBDA_API_KEY": KEY}
        cli = subprocess.run(
            [sys.executable, str(LAMBDA_DIR / "lambda_api.py"), "--api-base", mock.url,
             "terminate-confirm", "--name", "job-n", "--grace-seconds", "0.3",
             "--poll-seconds", "0.05"],
            env=env, capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
    assert result["confirmed"] is False and result["nothing_observed"] is True
    assert cli.returncode == api_mod.EXIT_NOTHING_OBSERVED
    assert json.loads(cli.stdout)["nothing_observed"] is True


def test_client_can_be_restricted_to_loopback():
    api_mod.LambdaAPI("http://127.0.0.1:9/api/v1", KEY, require_loopback=True)
    with pytest.raises(ValueError, match="loopback"):
        api_mod.LambdaAPI("https://example.invalid/api/v1", KEY, require_loopback=True)
