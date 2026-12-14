"""Common evaluation: run any policy over a fixed list of seeds for paired analysis.

A policy is an object with `act_with_info(batch) -> (choices, info)`, an object
with `act(batch) -> choices`, or a plain callable `batch -> choices`. If `info`
contains a boolean array `policy_fallback` (one entry per row), the per-seed
count of policy-side fallbacks is reported next to the engine's own count.

Every contender evaluated on the same seed list sees the same external
conditions; `paired_differences` then compares them seed by seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from oal.env import EnvFactory, as_act_fn, collect_episodes

SCALAR_KEYS = (
    "split_share",
    "on_time_share",
    "offered_value",
    "decisions",
    "fallbacks",
    "hard_violations",
    "digest",
)


def evaluate(
    policy: Any, env_factory: EnvFactory, seeds: Sequence[int], episodes_per_batch: int = 16
) -> list[dict[str, Any]]:
    """Return one outcome dict per seed, in the order of `seeds`.

    Each dict holds the seed, the engine's outcome fields (except per-decision
    mappings), the number of transitions, `policy_fallbacks`, `applied_mismatch` (rows
    whose applied action differed from the proposal) and `proposed_abstain`.
    """
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("evaluation seeds must be distinct")
    act_fn = as_act_fn(policy)
    envs: dict[int, Any] = {}
    results: dict[int, dict[str, Any]] = {}
    for start in range(0, len(seeds), episodes_per_batch):
        chunk = seeds[start : start + episodes_per_batch]
        if len(chunk) not in envs:
            envs[len(chunk)] = env_factory(len(chunk))
        env = envs[len(chunk)]
        fb_counts = np.zeros(len(chunk), np.int64)

        def counted(batch, _fb=fb_counts):
            choices, info = act_fn(batch)
            fb = info.get("policy_fallback") if info else None
            if fb is not None:
                np.add.at(_fb, batch.keys[:, 0].astype(np.int64), np.asarray(fb, np.int64))
            return choices, info

        ro = collect_episodes(env, counted, chunk)
        tr = ro.transitions
        per_slot = np.bincount(tr.episode, minlength=len(chunk))
        mismatch = np.bincount(
            tr.episode, weights=(tr.applied != tr.proposed), minlength=len(chunk)
        )
        abstain = np.bincount(tr.episode, weights=(tr.proposed < 0), minlength=len(chunk))
        for o in ro.outcomes:
            slot = int(o["episode"])
            row = {"seed": chunk[slot]}
            for k, v in o.items():
                if k in ("episode", "decision_outcomes"):
                    continue
                row[k] = v.item() if isinstance(v, np.generic) else v
            row["seed"] = chunk[slot]
            row["transitions"] = int(per_slot[slot])
            row["policy_fallbacks"] = int(fb_counts[slot])
            row["applied_mismatch"] = int(mismatch[slot])
            row["proposed_abstain"] = int(abstain[slot])
            results[chunk[slot]] = row
    return [results[s] for s in seeds]


def summarize(rows: list[dict[str, Any]], key: str = "split_share") -> dict[str, float]:
    x = np.array([r[key] for r in rows], np.float64)
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "p05": float(np.quantile(x, 0.05)),
        "fallback_rate": float(
            sum(r["fallbacks"] for r in rows) / max(1, sum(r["decisions"] for r in rows))
        ),
        "policy_fallback_rate": float(
            sum(r.get("policy_fallbacks", 0) for r in rows)
            / max(1, sum(r["transitions"] for r in rows))
        ),
    }


def paired_differences(
    a: list[dict[str, Any]],
    b: list[dict[str, Any]],
    key: str = "split_share",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Mean of (a - b) over common seeds with a percentile bootstrap 95% interval
    that resamples whole seeds."""
    ma = {r["seed"]: r[key] for r in a}
    mb = {r["seed"]: r[key] for r in b}
    common = sorted(set(ma) & set(mb))
    if not common:
        raise ValueError("no common seeds")
    d = np.array([ma[s] - mb[s] for s in common], np.float64)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, (n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "n": int(d.size),
        "mean": float(d.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }
