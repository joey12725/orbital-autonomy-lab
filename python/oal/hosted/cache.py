"""Recorded responses keyed by (source, model, cache key).

A trace replays without the network when every request it makes is in the cache. Each
entry is one JSON file, ``<root>/<source>/<model>/<cache key>.json``, holding the
request, the normalized response, the attempt count, latency and the cost charged when
it was recorded.

``source`` is ``live`` for responses from the API and ``mock`` for the deterministic
stand-in. The two never share a directory, so a mock answer cannot be replayed as a
model's answer. The cache key is the request hash for replicate 0 and a hash of the
request hash and the replicate index otherwise (:func:`~oal.hosted.request.cache_key`).

An entry whose ``response`` is null records a transport failure. A replay reproduces it;
a client with a transport ignores it and asks again (see
:meth:`~oal.hosted.client.HostedClient.decide`).

Hosted responses are private: keep the cache outside any directory that is published.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from .transport import SOURCES

_SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


class CacheMiss(KeyError):
    """A replay needed a response that was never recorded."""


class ResponseCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, source: str, model: str, key: str) -> Path:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if not _SAFE.match(model) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("model or cache key has unexpected characters")
        return self.root / source / model / f"{key}.json"

    def get(self, source: str, model: str, key: str) -> dict | None:
        p = self.path(source, model, key)
        if not p.exists():
            return None
        entry = json.loads(p.read_text(encoding="utf-8"))
        if entry.get("source") != source or entry.get("model") != model or entry.get("key") != key:
            raise ValueError(f"cache entry {p} does not match its key")
        return entry

    def put(self, entry: dict) -> Path:
        """Write atomically so a crash never leaves a partial entry."""
        p = self.path(entry["source"], entry["model"], entry["key"])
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

    def count(self, source: str | None = None) -> int:
        """Entries for one source, or for all sources."""
        if not self.root.exists():
            return 0
        pattern = f"{source}/*/*.json" if source is not None else "*/*/*.json"
        return sum(1 for _ in self.root.glob(pattern))

    def __len__(self) -> int:
        return self.count()
