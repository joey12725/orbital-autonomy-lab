"""A local imitation of the Lambda Cloud API endpoints used by this kit.

Serves on 127.0.0.1 only. It checks the API key, tracks instance status
(booting -> active -> terminating -> terminated) and records every request, so
the watchdog, preflight and the launch rehearsal can be tested without
contacting the real service. Status advances on reads: an instance becomes
active after `boot_polls` reads and disappears `terminate_polls` reads after a
terminate request. `fail_terminate` makes the next N terminate calls return
HTTP 500, to test retries. Faults the real service can show, for the failure
tests: `empty_listings` (the next N `GET /instances` return an empty list),
`dataless_listings` (the next N return a 200 body without `data`),
`launch_delay_s` (the launch request is answered, and the instance created,
only after this delay, so a client with a shorter timeout gives up first) and
`ghost_launch_after_s` (the launch request fails with HTTP 504 at once, but the
instance is created this many seconds later).

    python3 mock_lambda.py serve --port-file PATH [--state-file PATH]

reads the expected key from LAMBDA_API_KEY and serves until killed.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self

DEFAULT_TYPES = {"gpu_1x_a6000": 109, "gpu_1x_a100": 199}


class MockState:
    def __init__(self, api_key: str, *, price_cents: dict[str, int] | None = None):
        self.api_key = api_key
        self.price_cents = dict(price_cents or DEFAULT_TYPES)
        self.instances: dict[str, dict] = {}
        self.requests: list[dict] = []
        self.fail_terminate = 0
        self.boot_polls = 1
        self.terminate_polls = 1
        self.empty_listings = 0
        self.dataless_listings = 0
        self.launch_delay_s = 0.0
        self.ghost_launch_after_s: float | None = None
        self.lock = threading.Lock()
        self.state_file: Path | None = None
        self._next = 0

    def add_instance(self, name: str, status: str = "active", instance_type: str = "gpu_1x_a6000"):
        with self.lock:
            return self._create(name, instance_type, "us-test-1", status)

    def _create(self, name: str, itype: str, region: str, status: str) -> dict:
        self._next += 1
        inst = {
            "id": f"mock-{self._next:04d}",
            "name": name,
            "status": status,
            "ip": "127.0.0.1",
            "region": {"name": region},
            "instance_type": {"name": itype, "price_cents_per_hour": self.price_cents.get(itype)},
            "_reads": 0,
            "_launched_unix": time.time(),
            "_terminate_requested_unix": None,
            "_terminated_unix": None,
        }
        self.instances[inst["id"]] = inst
        return inst

    def _advance(self, inst: dict) -> None:
        inst["_reads"] += 1
        if inst["status"] == "booting" and inst["_reads"] >= self.boot_polls:
            inst["status"] = "active"
        elif inst["status"] == "terminating" and inst["_reads"] >= self.terminate_polls:
            inst["status"] = "terminated"
            inst["_terminated_unix"] = time.time()

    @staticmethod
    def public(inst: dict) -> dict:
        return {k: v for k, v in inst.items() if not k.startswith("_")}

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "instances": {k: dict(v) for k, v in self.instances.items()},
                "requests": list(self.requests),
            }

    def dump(self) -> None:
        if self.state_file is not None:
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snapshot(), indent=1, sort_keys=True))
            os.replace(tmp, self.state_file)


def _make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            return

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            if header == f"Bearer {state.api_key}":
                return True
            if header.startswith("Basic "):
                try:
                    user = base64.b64decode(header[6:]).decode().split(":", 1)[0]
                except ValueError:
                    return False
                return user == state.api_key
            return False

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            ok = self._authorized()
            with state.lock:
                state.requests.append(
                    {"method": method, "path": self.path, "authorized": ok, "t": time.time()}
                )
            if not ok:
                self._send(401, {"error": {"code": "global/invalid-api-key"}})
                return
            try:
                body = json.loads(raw) if raw else {}
            except ValueError:
                self._send(400, {"error": {"code": "global/invalid-parameters"}})
                return
            path = self.path.split("?", 1)[0].rstrip("/").removeprefix("/api/v1")
            if method == "POST" and path == "/instance-operations/launch":
                if state.ghost_launch_after_s is not None:
                    timer = threading.Timer(state.ghost_launch_after_s, self._ghost, (body,))
                    timer.daemon = True
                    timer.start()
                    self._send(504, {"error": {"code": "mock/gateway-timeout"}})
                    return
                if state.launch_delay_s:
                    time.sleep(state.launch_delay_s)  # outside the lock: other calls proceed
            with state.lock:
                code, obj = self._route(method, body)
            state.dump()
            self._send(code, obj)

        @staticmethod
        def _ghost(body: dict) -> None:
            with state.lock:
                state._create(
                    body.get("name", ""),
                    body.get("instance_type_name", ""),
                    body.get("region_name", ""),
                    "booting",
                )
            state.dump()

        def _route(self, method: str, body: dict) -> tuple[int, dict]:
            path = self.path.split("?", 1)[0].rstrip("/")
            prefix = "/api/v1"
            path = path.removeprefix(prefix)
            if method == "GET" and path == "/instance-types":
                return 200, {
                    "data": {
                        name: {
                            "instance_type": {"name": name, "price_cents_per_hour": cents},
                            "regions_with_capacity_available": [{"name": "us-test-1"}],
                        }
                        for name, cents in state.price_cents.items()
                    }
                }
            if method == "GET" and path == "/instances":
                if state.dataless_listings > 0:
                    state.dataless_listings -= 1
                    return 200, {"note": "mock body without data"}
                if state.empty_listings > 0:
                    state.empty_listings -= 1
                    return 200, {"data": []}
                out = []
                for inst in state.instances.values():
                    state._advance(inst)
                    if inst["status"] != "terminated":
                        out.append(MockState.public(inst))
                return 200, {"data": out}
            if method == "GET" and path.startswith("/instances/"):
                inst = state.instances.get(path.rsplit("/", 1)[-1])
                if inst is None:
                    return 404, {"error": {"code": "global/object-does-not-exist"}}
                state._advance(inst)
                if inst["status"] == "terminated":
                    return 404, {"error": {"code": "global/object-does-not-exist"}}
                return 200, {"data": MockState.public(inst)}
            if method == "POST" and path == "/instance-operations/launch":
                if body.get("file_system_names"):
                    return 400, {"error": {"code": "mock/persistent-storage-refused"}}
                itype = body.get("instance_type_name")
                if itype not in state.price_cents:
                    return 400, {"error": {"code": "instance-operations/launch/invalid-type"}}
                inst = state._create(
                    body.get("name", ""), itype, body.get("region_name", ""), "booting"
                )
                return 200, {"data": {"instance_ids": [inst["id"]]}}
            if method == "POST" and path == "/instance-operations/terminate":
                if state.fail_terminate > 0:
                    state.fail_terminate -= 1
                    return 500, {"error": {"code": "mock/transient"}}
                done = []
                for iid in body.get("instance_ids", []):
                    inst = state.instances.get(iid)
                    if inst is None or inst["status"] == "terminated":
                        return 404, {"error": {"code": "global/object-does-not-exist"}}
                    if inst["status"] != "terminating":
                        inst["status"] = "terminating"
                        inst["_reads"] = 0
                        inst["_terminate_requested_unix"] = time.time()
                    done.append(MockState.public(inst))
                return 200, {"data": {"terminated_instances": done}}
            return 404, {"error": {"code": "mock/unknown-endpoint"}}

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


class MockLambda:
    """Context manager running the mock API on a loopback port in a thread."""

    def __init__(self, api_key: str = "test-key", **kw):
        self.state = MockState(api_key, **kw)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/api/v1"

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port-file", required=True)
    s.add_argument("--state-file", default=None)
    s.add_argument("--boot-polls", type=int, default=1)
    s.add_argument("--terminate-polls", type=int, default=1)
    args = ap.parse_args(argv)
    key = os.environ.get("LAMBDA_API_KEY", "")
    if not key:
        raise SystemExit("LAMBDA_API_KEY must be set for the mock")
    mock = MockLambda(key)
    mock.state.boot_polls = args.boot_polls
    mock.state.terminate_polls = args.terminate_polls
    if args.state_file:
        mock.state.state_file = Path(args.state_file)
        mock.state.dump()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    with mock:
        tmp = Path(args.port_file + ".tmp")
        tmp.write_text(mock.url + "\n")
        os.replace(tmp, args.port_file)
        stop.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
