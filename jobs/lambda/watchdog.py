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
still covered. While waiting it polls status; if the instances it has seen are
already terminated it confirms and exits early. SIGHUP, SIGINT and SIGTERM are
ignored once armed; stopping it early requires SIGKILL, a deliberate act.

`--dry-run` performs every read but sends no terminate request and logs what
it would have terminated. `selftest` runs the real `arm` command in a child
process against the local mock API (`mock_lambda.py`), once with a transient
terminate failure and once in dry-run mode, and prints a JSON result. It never
contacts the real service.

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
    DEFAULT_API_BASE,
    ApiError,
    KeyMissing,
    LambdaAPI,
    api_key_from_env,
)

EXIT_CONFIRMED = 0
EXIT_UNCONFIRMED = 1
EXIT_USAGE = 2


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

    def targets(self) -> dict[str, str]:
        """{id: status} for instances matching the target that are not yet gone."""
        live = self.api.live_targets(name=self.instance_name, instance_id=self.instance_id)
        self.seen.update(live)
        return live

    # --- main loop -----------------------------------------------------------

    def run(self) -> int:
        self.phase("armed", deadline_unix=self.deadline)
        mono_deadline = time.monotonic() + max(0.0, self.deadline - time.time())
        while True:
            remaining = min(self.deadline - time.time(), mono_deadline - time.monotonic())
            if remaining <= 0:
                break
            try:
                live = self.targets()
                if self.seen and not live:
                    self.phase("terminated", reason="already gone before deadline")
                    return EXIT_CONFIRMED
            except ApiError as exc:
                self.log("status poll failed; timer continues", error=str(exc)[:200])
            self.save()
            time.sleep(max(0.0, min(self.poll_s, remaining)))
        return self.fire()

    def fire(self) -> int:
        self.phase("firing")
        give_up = time.monotonic() + self.confirm_timeout_s
        backoff = self.retry_s
        while time.monotonic() < give_up:
            try:
                live = self.targets()
                if not live:
                    self.phase("terminated", seen=sorted(self.seen))
                    return EXIT_CONFIRMED
                if self.dry_run:
                    self.phase("dry_run_fired", would_terminate=sorted(live))
                    return EXIT_CONFIRMED
                send = sorted(i for i, st in live.items() if st != "terminating")
                if send:
                    self.log("terminate request", ids=send)
                    self.api.terminate(send)
            except ApiError as exc:
                if exc.status in (401, 403):
                    self.log("API refused the key; cannot terminate", error=str(exc)[:200])
                    break
                self.log("terminate attempt failed; retrying", error=str(exc)[:200])
            time.sleep(min(backoff, max(0.0, give_up - time.monotonic())))
            backoff = min(backoff * 2, 30.0)
        self.phase("unconfirmed", seen=sorted(self.seen))
        (self.state_dir / "ALERT").write_text(
            "Watchdog could not confirm termination. Terminate the instance in the "
            "Lambda dashboard now and check billing.\n"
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


def _arm_child(url: str, key: str, state_dir: Path, name: str, deadline: float, *extra: str):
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
    passed = (
        live.pop("exit_code") == EXIT_CONFIRMED
        and all(live.values())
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
