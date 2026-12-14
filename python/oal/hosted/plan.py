"""Prespecified scenario subsets for costly hosted runs.

docs/policy-comparison.md: if hosted evaluation is costly, preselect a stratified subset
and rerun every contender on that same subset; repeat at medium effort on a prespecified
subset. The selection depends only on the scenario keys, their strata and a seed, and is
saved with its digest before any hosted call so it cannot be chosen after seeing results.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def stratified_subset(
    keys: Sequence[tuple], strata: Sequence[str], per_stratum: int, seed: int
) -> list[tuple]:
    """Up to ``per_stratum`` keys from each stratum, drawn without replacement.

    Keys are sorted within a stratum before drawing, so input order does not matter.
    Strata are processed in sorted order with independent child seeds.
    """
    if len(keys) != len(strata):
        raise ValueError("keys and strata must have equal length")
    if per_stratum < 1:
        raise ValueError("per_stratum must be positive")
    groups: dict[str, list[tuple]] = {}
    for k, s in zip(keys, strata, strict=True):
        groups.setdefault(str(s), []).append(tuple(k))
    names = sorted(groups)
    children = np.random.SeedSequence(seed).spawn(len(names))
    chosen: list[tuple] = []
    for name, child in zip(names, children, strict=True):
        members = sorted(set(groups[name]), key=lambda k: tuple(map(str, k)))
        rng = np.random.default_rng(child)
        take = min(per_stratum, len(members))
        idx = sorted(rng.choice(len(members), size=take, replace=False).tolist())
        chosen.extend(members[i] for i in idx)
    return chosen


def save_subset(path: str | Path, subset: Sequence[tuple], *, purpose: str, seed: int) -> str:
    """Write the subset as JSON and return its SHA-256, to be recorded before the run."""
    body = {"purpose": purpose, "seed": seed, "scenarios": [list(k) for k in subset]}
    text = json.dumps(body, sort_keys=True, indent=1) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_subset(path: str | Path) -> list[tuple]:
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    return [tuple(k) for k in body["scenarios"]]
