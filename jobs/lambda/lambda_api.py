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
client at `mock_lambda.py` on 127.0.0.1 and never at the real service.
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


def check_base(base: str) -> str:
    u = urllib.parse.urlparse(base)
    if u.scheme == "https" and u.hostname:
        return base.rstrip("/")
    if u.scheme == "http" and u.hostname:
        host = u.hostname
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if loopback:
            return base.rstrip("/")
    raise ValueError(f"refusing API base {base!r}: use https, or http only on loopback")


class LambdaAPI:
    def __init__(self, base: str, api_key: str, *, timeout: float = 20.0, auth: str = "basic"):
        if auth not in ("basic", "bearer"):
            raise ValueError("auth must be basic or bearer")
        self.base = check_base(base)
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

    # --- endpoints -----------------------------------------------------------

    def instance_types(self) -> dict:
        return self.request("GET", "/instance-types").get("data", {})

    def price_cents_per_hour(self, instance_type: str) -> int:
        entry = self.instance_types().get(instance_type)
        if not entry:
            raise ApiError(None, f"unknown instance type {instance_type}")
        return int(entry["instance_type"]["price_cents_per_hour"])

    def list_instances(self) -> list[dict]:
        return self.request("GET", "/instances").get("data", [])

    def get_instance(self, instance_id: str) -> dict | None:
        try:
            return self.request("GET", f"/instances/{urllib.parse.quote(instance_id)}").get("data")
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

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
        return list(
            self.request("POST", "/instance-operations/launch", body)["data"]["instance_ids"]
        )

    def terminate(self, instance_ids: list[str]) -> list[dict]:
        body = {"instance_ids": list(instance_ids)}
        data = self.request("POST", "/instance-operations/terminate", body).get("data", {})
        return list(data.get("terminated_instances", []))

    # --- helpers -------------------------------------------------------------

    def instances_named(self, name: str) -> list[dict]:
        return [i for i in self.list_instances() if i.get("name") == name]

    def is_gone(self, instance_id: str) -> bool:
        """True when the instance is terminated or no longer exists."""
        return self.status(instance_id) is None

    def status(self, instance_id: str) -> str | None:
        """Current status, or None once the instance is terminated or gone from every listing."""
        inst = self.get_instance(instance_id)
        if inst is not None and inst.get("status") not in GONE_STATUSES:
            return str(inst.get("status"))
        listed = [i for i in self.list_instances() if i.get("id") == instance_id]
        live = [i for i in listed if i.get("status") not in GONE_STATUSES]
        return str(live[0].get("status")) if live else None

    def live_targets(self, *, name: str | None, instance_id: str | None) -> dict[str, str]:
        """{id: status} for instances matching the name or id that are not yet gone."""
        ids = [i["id"] for i in self.instances_named(name)] if name else []
        if instance_id and instance_id not in ids:
            ids.append(instance_id)
        out = {}
        for iid in ids:
            st = self.status(iid)
            if st is not None:
                out[iid] = st
        return out


# --- command line for launch.sh -----------------------------------------------------


def terminate_and_confirm(
    api: LambdaAPI,
    *,
    name: str | None,
    instance_id: str | None,
    timeout_s: float,
    poll_s: float = 5.0,
) -> dict:
    """Terminate every matching instance and poll until the API reports all gone."""
    import time

    give_up = time.monotonic() + timeout_s
    seen: set[str] = set()
    attempts = 0
    while time.monotonic() < give_up:
        try:
            live = api.live_targets(name=name, instance_id=instance_id)
            seen.update(live)
            if not live:
                return {"confirmed": True, "instances": sorted(seen), "attempts": attempts}
            send = [i for i, st in live.items() if st != "terminating"]
            if send:
                attempts += 1
                api.terminate(send)
        except ApiError as exc:
            if exc.status in (401, 403):
                break
        time.sleep(min(poll_s, max(0.0, give_up - time.monotonic())))
    return {"confirmed": False, "instances": sorted(seen), "attempts": attempts}


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    import time

    ap = argparse.ArgumentParser(description="Lambda API operations used by launch.sh.")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--auth", choices=("basic", "bearer"), default="basic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    la = sub.add_parser("launch")
    la.add_argument("--name", required=True)
    la.add_argument("--region", required=True)
    la.add_argument("--instance-type", required=True)
    la.add_argument("--ssh-key-name", required=True)
    wa = sub.add_parser("wait-active")
    wa.add_argument("--id", required=True)
    wa.add_argument("--timeout-seconds", type=float, default=1200)
    wa.add_argument("--poll-seconds", type=float, default=10)
    sub.add_parser("list", help="running instances on the account")
    qt = sub.add_parser("quote", help="listed hourly price of an instance type")
    qt.add_argument("--instance-type", required=True)
    tc = sub.add_parser("terminate-confirm")
    tc.add_argument("--name", default=None)
    tc.add_argument("--id", default=None)
    tc.add_argument("--timeout-seconds", type=float, default=900)
    tc.add_argument("--poll-seconds", type=float, default=5)
    args = ap.parse_args(argv)
    try:
        api = LambdaAPI(args.api_base, api_key_from_env(), auth=args.auth)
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
        )
        print(json.dumps(result))
        return 0 if result["confirmed"] else 1
    except (ApiError, KeyMissing, ValueError) as exc:
        print(f"lambda_api: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
