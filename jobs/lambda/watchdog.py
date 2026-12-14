"""Independent termination timer for one Lambda instance. Standard library only.

    LAMBDA_API_KEY=... python3 watchdog.py arm --deadline-unix T \
        (--instance-name NAME | --instance-id ID) --state-dir DIR [--api-base URL]
    python3 watchdog.py selftest

`arm` runs on the operator's machine, not on the instance, and knows nothing
about training. At the wall-clock deadline (or the equivalent monotonic
deadline, whichever comes first) it asks the provider API to terminate every
instance matching the target, retries with backoff, and exits 0 only after
the API reports the instances gone. Targeting by name lets it be armed before
the launch request, so an instance created by a launch call that timed out is
still covered. Ids written one per line to DIR/instance_ids (launch.sh writes
the id the launch request returned) are targeted too, so an instance whose
name the provider changed is still covered.

Only instances the API has actually returned count as observed, and every id
observed before is re-read individually on each poll, so a listing that lags,
drops entries or comes back without data never ends the watch. While waiting,
it exits early only after two consecutive polls show every observed instance
gone. At the deadline, if no matching instance was ever observed, it keeps
looking until the confirmation timeout and then reports UNCONFIRMED with an
ALERT file: it cannot tell "never launched" from "launched under another name".
SIGHUP, SIGINT and SIGTERM are ignored once armed; stopping it early requires
SIGKILL, a deliberate act.

`--dry-run` performs every read but sends no terminate request and logs what
it would have terminated. `selftest` runs the real `arm` command in a child
process against the local mock API (`mock_lambda.py`): once with a transient
terminate failure, once with empty listings while it waits, once in dry-run
mode and once with a wrong key, and prints a JSON result. It never contacts
the real service.

State is written to DIR/watchdog.json (phase, target, deadline, heartbeat) and
DIR/watchdog.log. The API key is never written or logged.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lambda_api import (
    API_KEY_ENV,
    CONFIRM_OBSERVATIONS,
    DEFAULT_API_BASE,
    ApiError,
    KeyMissing,
    LambdaAPI,
    api_key_from_env,
    live_of,
)

EXIT_CONFIRMED = 0
EXIT_UNCONFIRMED = 1
EXIT_USAGE = 2
ANNOUNCED_IDS = "instance_ids"


class Watchdog:
    def __init__(
        self,
        api: LambdaAPI,
        *,
        deadline_unix: float,
        state_dir: Path,
        instance_id: str | None = None,
        instance_name: str | None = None,
        poll_s: float = 30.0,
        confirm_timeout_s: float = 900.0,
        retry_s: float = 1.0,
        dry_run: bool = False,
    ):
        if not instance_id and not instance_name:
            raise ValueError("need an instance id or name")
        self.api = api
        self.deadline = deadline_unix
        self.state_dir = state_dir
        self.instance_id = instance_id
        self.instance_name = instance_name
        self.poll_s = poll_s
        self.confirm_timeout_s = confirm_timeout_s
        self.retry_s = retry_s
        self.dry_run = dry_run
        self.seen: set[str] = set()
        self.state: dict = {
            "pid": os.getpid(),
            "deadline_unix": deadline_unix,
            "target": {"id": instance_id, "name": instance_name},
            "dry_run": dry_run,
            "api_base": api.base,
            "phase": "armed",
            "events": [],
        }
        state_dir.mkdir(parents=True, exist_ok=True)

    # --- bookkeeping ---------------------------------------------------------

    def log(self, msg: str, **fields) -> None:
        rec = {"t": round(time.time(), 3), "msg": msg, **fields}
        with open(self.state_dir / "watchdog.log", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
        self.state["events"] = (self.state["events"] + [rec])[-50:]
        self.save()

    def save(self) -> None:
        self.state["heartbeat_unix"] = round(time.time(), 3)
        path = self.state_dir / "watchdog.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True))
        os.replace(tmp, path)

    def phase(self, name: str, **fields) -> None:
        self.state["phase"] = name
        self.log(f"phase {name}", **fields)

    # --- targets -------------------------------------------------------------

    def announced(self) -> set[str]:
        """Ids written to DIR/instance_ids by the launcher, plus --instance-id."""
        ids = {self.instance_id} if self.instance_id else set()
        try:
            text = (self.state_dir / ANNOUNCED_IDS).read_text()
        except OSError:
            return ids
        return ids | {ln.strip() for ln in text.splitlines() if ln.strip()}

    def targets(self) -> dict[str, str]:
        """{id: status} for matching instances that are still running.

        Re-reads every id observed before and every announced id, not only the
        current listing. Records each id the API returned in `self.seen`.
        """
        observed = self.api.observe(
            name=self.instance_name, instance_ids=self.seen | self.announced()
        )
        new = {i for i, st in observed.items() if st is not None} - self.seen
        if new:
            self.seen |= new
            self.state["seen"] = sorted(self.seen)
            self.log("observed", ids=sorted(new))
        return live_of(observed)

    # --- main loop -----------------------------------------------------------

    def run(self) -> int:
        self.phase("armed", deadline_unix=self.deadline)
        mono_deadline = time.monotonic() + max(0.0, self.deadline - time.time())
        gone_streak = 0
        while True:
            remaining = min(self.deadline - time.time(), mono_deadline - time.monotonic())
            if remaining <= 0:
                break
            try:
                live = self.targets()
                gone_streak = gone_streak + 1 if self.seen and not live else 0
                if gone_streak >= CONFIRM_OBSERVATIONS:
                    self.phase(
                        "terminated", reason="already gone before deadline", seen=sorted(self.seen)
                    )
                    return EXIT_CONFIRMED
            except ApiError as exc:
                gone_streak = 0
                self.log("status poll failed; timer continues", error=str(exc)[:200])
            self.save()
            time.sleep(max(0.0, min(self.poll_s, remaining)))
        return self.fire()

    def fire(self) -> int:
        self.phase("firing")
        give_up = time.monotonic() + self.confirm_timeout_s
        backoff = self.retry_s
        gone_streak = 0
        while time.monotonic() < give_up:
            try:
                live = self.targets()
                if not live:
                    gone_streak += 1
                    if self.seen and gone_streak >= CONFIRM_OBSERVATIONS:
                        self.phase("terminated", seen=sorted(self.seen))
                        return EXIT_CONFIRMED
                    # Nothing observed yet: keep looking until the confirmation timeout.
                else:
                    gone_streak = 0
                if live and self.dry_run:
                    self.phase("dry_run_fired", would_terminate=sorted(live))
                    return EXIT_CONFIRMED
                send = sorted(i for i, st in live.items() if st != "terminating")
                if send:
                    self.log("terminate request", ids=send)
                    self.api.terminate(send)
            except ApiError as exc:
                gone_streak = 0
                if exc.status in (401, 403):
                    self.log("API refused the key; cannot terminate", error=str(exc)[:200])
                    break
                self.log("terminate attempt failed; retrying", error=str(exc)[:200])
            time.sleep(min(backoff, max(0.0, give_up - time.monotonic())))
            backoff = min(backoff * 2, 30.0)
        reason = "terminate not confirmed" if self.seen else "no matching instance ever observed"
        self.phase("unconfirmed", seen=sorted(self.seen), reason=reason)
        (self.state_dir / "ALERT").write_text(
            f"Watchdog could not confirm termination ({reason}; target "
            f"{json.dumps(self.state['target'])}). Check the Lambda dashboard now, "
            "terminate any instance from this run and check billing.\n"
        )
        return EXIT_UNCONFIRMED


def _ignore_signals() -> None:
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: None)


def cmd_arm(args) -> int:
    try:
        key = api_key_from_env()
    except KeyMissing as exc:
        print(f"watchdog: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        api = LambdaAPI(args.api_base, key, auth=args.auth)
    except ValueError as exc:
        print(f"watchdog: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        api.list_instances()
    except ApiError as exc:
        print(f"watchdog: API check failed at arm time: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.deadline_unix <= time.time() - 3600:
        print("watchdog: deadline is more than an hour in the past", file=sys.stderr)
        return EXIT_USAGE
    dog = Watchdog(
        api,
        deadline_unix=args.deadline_unix,
        state_dir=Path(args.state_dir),
        instance_id=args.instance_id,
        instance_name=args.instance_name,
        poll_s=args.poll_seconds,
        confirm_timeout_s=args.confirm_timeout_seconds,
        retry_s=args.retry_seconds,
        dry_run=args.dry_run,
    )
    _ignore_signals()
    return dog.run()


# --- self-test ----------------------------------------------------------------------


def _arm_cmd(url: str, key: str, state_dir: Path, name: str, deadline: float, *extra: str):
    env = {k: v for k, v in os.environ.items() if k != API_KEY_ENV}
    env[API_KEY_ENV] = key
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "arm",
        "--api-base",
        url,
        "--instance-name",
        name,
        "--deadline-unix",
        f"{deadline:.3f}",
        "--state-dir",
        str(state_dir),
        "--poll-seconds",
        "0.2",
        "--confirm-timeout-seconds",
        "20",
        "--retry-seconds",
        "0.2",
        *extra,
    ]
    return cmd, env


def _arm_child(url: str, key: str, state_dir: Path, name: str, deadline: float, *extra: str):
    cmd, env = _arm_cmd(url, key, state_dir, name, deadline, *extra)
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60, check=False)


def selftest() -> dict:
    from mock_lambda import MockLambda

    key = "selftest-key-not-a-secret"
    results: dict = {}
    with tempfile.TemporaryDirectory(prefix="oal-watchdog-") as tmp, MockLambda(key) as mock:
        mock.state.fail_terminate = 1
        mock.state.terminate_polls = 2
        inst = mock.state.add_instance("oal-selftest")
        t0 = time.time()
        proc = _arm_child(mock.url, key, Path(tmp) / "live", "oal-selftest", t0 + 1.0)
        snap = mock.state.snapshot()
        posts = [r for r in snap["requests"] if r["method"] == "POST"]
        results["live"] = {
            "exit_code": proc.returncode,
            "instance_terminated": snap["instances"][inst["id"]]["status"] == "terminated",
            "terminate_requested_after_deadline": bool(
                snap["instances"][inst["id"]]["_terminate_requested_unix"]
                and snap["instances"][inst["id"]]["_terminate_requested_unix"] >= t0 + 1.0
            ),
            "retried_after_failure": len(posts) >= 2,
            "all_requests_authorized": all(r["authorized"] for r in snap["requests"]),
        }
        lag = mock.state.add_instance("oal-selftest-lag")
        t1 = time.time() + 2.0
        cmd, env = _arm_cmd(mock.url, key, Path(tmp) / "lag", "oal-selftest-lag", t1)
        child = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)  # the child has observed the instance by now
        mock.state.empty_listings = 2  # a listing that lags must not end the watch
        rc = child.wait(timeout=60)
        snap = mock.state.snapshot()["instances"][lag["id"]]
        results["lagging_listing"] = {
            "exit_code": rc,
            "terminated_at_deadline_not_before": snap["status"] == "terminated"
            and (snap["_terminate_requested_unix"] or 0) >= t1,
        }
        dry = mock.state.add_instance("oal-selftest-dry")
        n_before = len(mock.state.snapshot()["requests"])
        proc = _arm_child(
            mock.url, key, Path(tmp) / "dry", "oal-selftest-dry", time.time() + 0.5, "--dry-run"
        )
        snap = mock.state.snapshot()
        new = snap["requests"][n_before:]
        results["dry_run"] = {
            "exit_code": proc.returncode,
            "no_terminate_sent": not any(r["method"] == "POST" for r in new),
            "instance_still_active": snap["instances"][dry["id"]]["status"] == "active",
        }
        proc = _arm_child(mock.url, "wrong-key", Path(tmp) / "bad", "x", time.time() + 0.2)
        results["wrong_key"] = {"refused_at_arm": proc.returncode == EXIT_USAGE}
    live = results["live"]
    lag = results["lagging_listing"]
    passed = (
        live.pop("exit_code") == EXIT_CONFIRMED
        and all(live.values())
        and lag.pop("exit_code") == EXIT_CONFIRMED
        and all(lag.values())
        and results["dry_run"].pop("exit_code") == EXIT_CONFIRMED
        and all(results["dry_run"].values())
        and results["wrong_key"]["refused_at_arm"]
    )
    return {"passed": passed, "unix": round(time.time(), 3), "results": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent termination timer.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arm")
    a.add_argument("--deadline-unix", type=float, required=True)
    a.add_argument("--instance-id", default=None)
    a.add_argument("--instance-name", default=None)
    a.add_argument("--state-dir", required=True)
    a.add_argument("--api-base", default=DEFAULT_API_BASE)
    a.add_argument("--auth", choices=("basic", "bearer"), default="basic")
    a.add_argument("--poll-seconds", type=float, default=30.0)
    a.add_argument("--confirm-timeout-seconds", type=float, default=900.0)
    a.add_argument("--retry-seconds", type=float, default=1.0, help="first retry backoff")
    a.add_argument("--dry-run", action="store_true")
    sub.add_parser("selftest")
    args = ap.parse_args(argv)
    if args.cmd == "arm":
        if not args.instance_id and not args.instance_name:
            ap.error("give --instance-id or --instance-name")
        return cmd_arm(args)
    result = selftest()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
