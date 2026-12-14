"""Canonical bytes and hashes shared by the dataset, the trainer and the launch kit.

Canonical JSON is UTF-8, keys sorted, no insignificant whitespace, and no NaN
or infinity. Two objects with equal canonical bytes are the same object for
every hash in this package. The functions here are standard library only so
that `jobs/lambda/freeze.py` can reproduce them without the virtualenv.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_bytes(obj: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding of `obj`."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_hex(canonical_bytes(obj))


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def lines_sha256(lines: list[bytes]) -> str:
    """Hash a sequence of canonical lines, each terminated by a newline."""
    h = hashlib.sha256()
    for line in lines:
        h.update(line)
        h.update(b"\n")
    return h.hexdigest()
