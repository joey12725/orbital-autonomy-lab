"""Minimal Lambda Cloud API client. Standard library only.

Endpoints used (Lambda Cloud API v1; recheck the reference at rental time):

    GET  /instance-types                       price quote and capacity
    GET  /instances                            running instances
    GET  /instances/{id}                       one instance
    POST /instance-operations/launch           {"region_name", "instance_type_name",
                                                "ssh_key_names", "file_system_names",
                                                "quantity", "name"}
    POST /instance-operations/terminate        {"instance_ids": [...]}

The API key is read from the environment only (`LAMBDA_API_KEY`), never from
arguments or files, and is never logged. A non-loopback base URL must use
https, so the key cannot leave this machine in clear text. Tests point the
client at `mock_lambda.py` on 127.0.0.1 and never at the real service;
`--require-loopback` (used by the rehearsal) refuses any other host.

A 200 response without a `data` member of the expected type is an error, never
an empty account. Termination is confirmed only for instances the API has
actually returned at least once, after two consecutive observations in which
none of them is running; every id seen before is re-read individually, so a
listing that lags or drops entries cannot confirm anything.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API_BASE = "https://cloud.lambda.ai/api/v1"
API_KEY_ENV = "LAMBDA_API_KEY"
GONE_STATUSES = frozenset({"terminated"})
CONFIRM_OBSERVATIONS = 2  # consecutive all-gone observations before termination is confirmed
DEFAULT_GRACE_S = 300.0  # how long to look for an instance by name before "none observed"
EXIT_CONFIRMED = 0
EXIT_UNCONFIRMED = 1
EXIT_ERROR = 2
EXIT_NOTHING_OBSERVED = 3


class ApiError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(f"Lambda API error {status}: {message}")
        self.status = status


class KeyMissing(RuntimeError):
    pass


def api_key_from_env(var: str = API_KEY_ENV) -> str:
    key = os.environ.get(var, "")
    if not key.strip():
        raise KeyMissing(f"{var} is not set; export it in the launching shell only")
    return key.strip()


def _loopback_host(host: str | None) -> bool:
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def check_base(base: str, *, require_loopback: bool = False) -> str:
    u = urllib.parse.urlparse(base)
    if require_loopback and not _loopback_host(u.hostname):
        raise ValueError(f"refusing API base {base!r}: the rehearsal needs a loopback host")
    if u.scheme == "https" and u.hostname:
        return base.rstrip("/")
    if u.scheme == "http" and _loopback_host(u.hostname):
        return base.rstrip("/")
    raise ValueError(f"refusing API base {base!r}: use https, or http only on loopback")


class LambdaAPI:
    def __init__(
        self,
        base: str,
        api_key: str,
        *,
        timeout: float = 20.0,
        auth: str = "basic",
        require_loopback: bool = False,
    ):
        if auth not in ("basic", "bearer"):
            raise ValueError("auth must be basic or bearer")
        self.base = check_base(base, require_loopback=require_loopback)
        self._key = api_key
        self.timeout = timeout
        self.auth = auth

    def __repr__(self) -> str:  # never show the key
        return f"LambdaAPI(base={self.base!r}, auth={self.auth!r})"

    def _headers(self) -> dict[str, str]:
        if self.auth == "bearer":
            value = f"Bearer {self._key}"
        else:
            value = "Basic " + base64.b64encode(f"{self._key}:".encode()).decode()
        return {"Authorization": value, "Accept": "application/json"}

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None
        headers = self._headers()
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise ApiError(exc.code, detail) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ApiError(None, f"{type(exc).__name__}: {exc}") from None
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            raise ApiError(None, "response is not JSON") from None

    @staticmethod
    def _data(resp: dict, kind: type, what: str):
        data = resp.get("data") if isinstance(resp, dict) else None
        if not isinstance(data, kind):
            raise ApiError(None, f"{what}: response has no '{kind.__name__}' data member")
        return data

    # --- endpoints -----------------------------------------------------------

    def instance_types(self) -> dict:
        return self._data(self.request("GET", "/instance-types"), dict, "instance types")

    def price_cents_per_hour(self, instance_type: str) -> int:
        entry = self.instance_types().get(instance_type)
        if not entry:
            raise ApiError(None, f"unknown instance type {instance_type}")
        return int(entry["instance_type"]["price_cents_per_hour"])

    def list_instances(self) -> list[dict]:
        rows = self._data(self.request("GET", "/instances"), list, "instance list")
        if not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
            raise ApiError(None, "instance list: an entry has no id")
        return rows

    def get_instance(self, instance_id: str) -> dict | None:
        try:
            resp = self.request("GET", f"/instances/{urllib.parse.quote(instance_id)}")
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise
        return self._data(resp, dict, f"instance {instance_id}")

    def launch(
        self,
        *,
        region: str,
        instance_type: str,
        ssh_key_names: list[str],
        name: str,
        file_system_names: list[str] | None = None,
    ) -> list[str]:
        if file_system_names:
            raise ValueError("persistent file systems are not allowed for this job")
        body = {
            "region_name": region,
            "instance_type_name": instance_type,
            "ssh_key_names": ssh_key_names,
            "file_system_names": [],
            "quantity": 1,
            "name": name,
        }
        data = self._data(self.request("POST", "/instance-operations/launch", body), dict, "launch")
        return list(data["instance_ids"])

    def terminate(self, instance_ids: list[str]) -> list[dict]:
        body = {"instance_ids": list(instance_ids)}
        resp = self.request("POST", "/instance-operations/terminate", body)
        return list(self._data(resp, dict, "terminate").get("terminated_instances", []))

    # --- helpers -------------------------------------------------------------

    def instances_named(self, name: str) -> list[dict]:
        return [i for i in self.list_instances() if i.get("name") == name]

    def observe(self, *, name: str | None, instance_ids=()) -> dict[str, str | None]:
        """{id: status} for every instance listed under `name` and every id given.

        An id missing from the listing, or listed as terminated, is re-read on
        its own, because listings can lag or drop entries. The status is None
        when the API no longer returns the instance at all.
        """
        by_id = {i["id"]: i for i in self.list_instances()}
        ids = {i for i in instance_ids if i}
        if name:
            ids |= {iid for iid, inst in by_id.items() if inst.get("name") == name}
        out: dict[str, str | None] = {}
        for iid in sorted(ids):
            inst = by_id.get(iid)
            if inst is None or inst.get("status") in GONE_STATUSES:
                inst = self.get_instance(iid) or inst
            out[iid] = None if inst is None else str(inst.get("status"))
        return out

    def status(self, instance_id: str) -> str | None:
        """Current status, or None once the instance is terminated or gone."""
        st = self.observe(name=None, instance_ids=[instance_id]).get(instance_id)
        return None if st in GONE_STATUSES else st

    def is_gone(self, instance_id: str) -> bool:
        """True when the instance is terminated or no longer exists."""
        return self.status(instance_id) is None


def live_of(observed: dict[str, str | None]) -> dict[str, str]:
    """The observed instances that are still running (not terminated or gone)."""
    return {i: s for i, s in observed.items() if s is not None and s not in GONE_STATUSES}


# --- command line for launch.sh -----------------------------------------------------


def terminate_and_confirm(
    api: LambdaAPI,
    *,
    name: str | None,
    instance_id: str | None,
    timeout_s: float,
    poll_s: float = 5.0,
    grace_s: float = DEFAULT_GRACE_S,
) -> dict:
    """Terminate every matching instance and poll until the API reports all of them gone.

    Confirmed only when at least one instance was actually returned by the API
    (and, when `instance_id` is given, that one), and two consecutive
    observations then show none of them running. If nothing is observed within
    `grace_s` the result is `nothing_observed`: not a confirmation, because an
    instance created by a launch request that failed on this side can still
    appear later.
    """
    import time

    start = time.monotonic()
    give_up = start + timeout_s
    seen: set[str] = set()
    attempts = 0
    gone_streak = 0

    def result(confirmed: bool, nothing: bool = False) -> dict:
        return {
            "confirmed": confirmed,
            "nothing_observed": nothing,
            "instances": sorted(seen),
            "attempts": attempts,
        }

    while time.monotonic() < give_up:
        try:
            known = seen | ({instance_id} if instance_id else set())
            observed = api.observe(name=name, instance_ids=known)
            seen.update(i for i, st in observed.items() if st is not None)
            live = live_of(observed)
            if live:
                gone_streak = 0
                send = sorted(i for i, st in live.items() if st != "terminating")
                if send:
                    attempts += 1
                    api.terminate(send)
            else:
                gone_streak += 1
                complete = seen and (instance_id is None or instance_id in seen)
                if gone_streak >= CONFIRM_OBSERVATIONS and complete:
                    return result(True)
                if not seen and time.monotonic() - start >= grace_s:
                    return result(False, nothing=True)
        except ApiError as exc:
            gone_streak = 0
            if exc.status in (401, 403):
                break
        time.sleep(min(poll_s, max(0.0, give_up - time.monotonic())))
    return result(False, nothing=not seen)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    import time

    ap = argparse.ArgumentParser(description="Lambda API operations used by launch.sh.")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--auth", choices=("basic", "bearer"), default="basic")
    ap.add_argument("--request-timeout", type=float, default=20.0, help="seconds per request")
    ap.add_argument(
        "--require-loopback", action="store_true", help="refuse any non-loopback API base"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-base", help="validate the API base; no request is made")
    la = sub.add_parser("launch")
    la.add_argument("--name", required=True)
    la.add_argument("--region", required=True)
    la.add_argument("--instance-type", required=True)
    la.add_argument("--ssh-key-name", required=True)
    wa = sub.add_parser("wait-active")
    wa.add_argument("--id", required=True)
    wa.add_argument("--timeout-seconds", type=float, default=1200)
    wa.add_argument("--poll-seconds", type=float, default=10)
    wa.add_argument("--expect-name", default=None, help="fail unless the instance has this name")
    sub.add_parser("list", help="running instances on the account")
    qt = sub.add_parser("quote", help="listed hourly price of an instance type")
    qt.add_argument("--instance-type", required=True)
    tc = sub.add_parser("terminate-confirm")
    tc.add_argument("--name", default=None)
    tc.add_argument("--id", default=None)
    tc.add_argument("--timeout-seconds", type=float, default=900)
    tc.add_argument("--poll-seconds", type=float, default=5)
    tc.add_argument("--grace-seconds", type=float, default=DEFAULT_GRACE_S)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check-base":
            print(check_base(args.api_base, require_loopback=args.require_loopback))
            return 0
        api = LambdaAPI(
            args.api_base,
            api_key_from_env(),
            auth=args.auth,
            timeout=args.request_timeout,
            require_loopback=args.require_loopback,
        )
        if args.cmd == "launch":
            ids = api.launch(
                region=args.region,
                instance_type=args.instance_type,
                ssh_key_names=[args.ssh_key_name],
                name=args.name,
            )
            print(json.dumps({"instance_ids": ids}))
            return 0
        if args.cmd == "wait-active":
            give_up = time.monotonic() + args.timeout_seconds
            while time.monotonic() < give_up:
                inst = api.get_instance(args.id)
                if inst and args.expect_name and inst.get("name") != args.expect_name:
                    print(json.dumps({"id": args.id, "status": "name mismatch",
                                      "name": inst.get("name")}))  # fmt: skip
                    return 1
                if inst and inst.get("status") == "active" and inst.get("ip"):
                    print(json.dumps({"id": args.id, "ip": inst["ip"]}))
                    return 0
                if inst is None or inst.get("status") in ("terminating", "terminated", "unhealthy"):
                    print(json.dumps({"id": args.id, "status": inst and inst.get("status")}))
                    return 1
                time.sleep(args.poll_seconds)
            print(json.dumps({"id": args.id, "status": "timeout"}))
            return 1
        if args.cmd == "list":
            rows = [
                {k: i.get(k) for k in ("id", "name", "status", "ip")}
                | {"type": (i.get("instance_type") or {}).get("name")}
                for i in api.list_instances()
            ]
            print(json.dumps(rows, indent=1))
            return 0
        if args.cmd == "quote":
            cents = api.price_cents_per_hour(args.instance_type)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
            print(json.dumps({"rate_usd_per_hour": f"{cents / 100:.2f}", "quoted_at_utc": stamp}))
            return 0
        if not args.name and not args.id:
            ap.error("terminate-confirm needs --name or --id")
        result = terminate_and_confirm(
            api,
            name=args.name,
            instance_id=args.id,
            timeout_s=args.timeout_seconds,
            poll_s=args.poll_seconds,
            grace_s=args.grace_seconds,
        )
        print(json.dumps(result))
        if result["confirmed"]:
            return EXIT_CONFIRMED
        return EXIT_NOTHING_OBSERVED if result["nothing_observed"] else EXIT_UNCONFIRMED
    except (ApiError, KeyMissing, ValueError) as exc:
        print(f"lambda_api: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
