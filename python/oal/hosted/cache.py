"""Recorded responses keyed by (model, full request hash).

A trace replays without the network when every request it makes is in the cache. Each
entry is one JSON file, ``<root>/<model>/<request hash>.json``, holding the request, the
normalized response, the attempt count, latency and the cost charged when it was
recorded. Hosted responses are private: keep the cache outside any directory that is
published.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


class CacheMiss(KeyError):
    """A replay needed a response that was never recorded."""


class ResponseCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, model: str, req_hash: str) -> Path:
        if not _SAFE.match(model) or not re.fullmatch(r"[0-9a-f]{64}", req_hash):
            raise ValueError("model or request hash has unexpected characters")
        return self.root / model / f"{req_hash}.json"

    def get(self, model: str, req_hash: str) -> dict | None:
        p = self.path(model, req_hash)
        if not p.exists():
            return None
        entry = json.loads(p.read_text(encoding="utf-8"))
        if entry.get("model") != model or entry.get("request_hash") != req_hash:
            raise ValueError(f"cache entry {p} does not match its key")
        return entry

    def put(self, entry: dict) -> Path:
        """Write atomically so a crash never leaves a partial entry."""
        p = self.path(entry["model"], entry["request_hash"])
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, sort_keys=True, indent=1)
            os.replace(tmp, p)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return p

    def __len__(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.exists() else 0
