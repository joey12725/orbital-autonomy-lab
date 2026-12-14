"""Training-seed variability, reported apart from scenario uncertainty.

The primary paired interval averages a learned configuration's training seeds within
each scenario and resamples scenarios. That interval answers "how sure are we about this
configuration on new scenarios", not "how much does retraining move the result".
docs/policy-comparison.md asks for at least three training seeds per learned
configuration and for their variability to be tracked separately. This module reports,
for each policy:

- the mean over the common scenarios for each training seed,
- the spread of those means (standard deviation with ``ddof=1``, minimum and maximum),
- optionally, each training seed's own paired difference against a baseline with its
  own scenario bootstrap interval.

Only scenarios that every training seed of the policy (and the baseline) ran are used,
so seeds are compared on the same scenarios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .paired import DEFAULT_KEY, DEFAULT_RESAMPLES, PairedDifference, _plain, paired_difference


@dataclass(frozen=True)
class TrainingSeedSummary:
    policy: str
    training_seeds: tuple
    seed_means: np.ndarray
    sd: float
    minimum: float
    maximum: float
    n_scenarios: int
    differences: dict[object, PairedDifference] | None


def training_seed_summary(
    columns: Mapping[str, ArrayLike],
    value: str,
    *,
    policy: str = "policy",
    training_seed: str = "training_seed",
    key: Sequence[str] = DEFAULT_KEY,
    policies: Sequence[str] | None = None,
    baseline: str | None = None,
    scale: float = 100.0,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, TrainingSeedSummary]:
    """Per-training-seed means and spread for each policy with a training-seed column.

    Rows with a missing training seed (``None`` or NaN), such as rule policies, are
    skipped for that policy. The baseline's runs are averaged over its own training
    seeds, if any, before pairing. Values are multiplied by ``scale``.
    """
    pol = np.asarray(columns[policy], dtype=object)
    ts = np.asarray(columns[training_seed], dtype=object)
    val = np.asarray(columns[value], dtype=float)
    keys = (
        [
            tuple(_plain(c[i]) for c in (np.asarray(columns[k], dtype=object) for k in key))
            for i in range(len(pol))
        ]
        if len(pol)
        else []
    )

    def is_missing(x: object) -> bool:
        return x is None or (isinstance(x, float) and np.isnan(x))

    base_by_key: dict[tuple, list[float]] = {}
    if baseline is not None:
        for i in range(len(pol)):
            if pol[i] == baseline and np.isfinite(val[i]):
                base_by_key.setdefault(keys[i], []).append(val[i])
        if not base_by_key:
            raise ValueError(f"baseline {baseline!r} has no rows")

    names = list(policies) if policies is not None else sorted(set(pol.tolist()))
    out: dict[str, TrainingSeedSummary] = {}
    for p in names:
        cells: dict[object, dict[tuple, list[float]]] = {}
        for i in range(len(pol)):
            if pol[i] != p or is_missing(ts[i]) or not np.isfinite(val[i]):
                continue
            cells.setdefault(_plain(ts[i]), {}).setdefault(keys[i], []).append(val[i])
        if not cells:
            continue
        seeds = tuple(sorted(cells, key=lambda x: (str(type(x)), x)))
        common = set.intersection(*(set(cells[s]) for s in seeds))
        if baseline is not None:
            common &= set(base_by_key)
        common_sorted = sorted(common, key=lambda k: tuple(str(x) for x in k))
        if not common_sorted:
            raise ValueError(f"training seeds of {p!r} share no scenarios")
        per_seed = np.array(
            [[np.mean(cells[s][k]) for k in common_sorted] for s in seeds], dtype=float
        )
        means = scale * per_seed.mean(axis=1)
        diffs = None
        if baseline is not None:
            b = np.array([np.mean(base_by_key[k]) for k in common_sorted])
            diffs = {
                s: paired_difference(
                    per_seed[j],
                    b,
                    scale=scale,
                    n_resamples=n_resamples,
                    seed=seed,
                    confidence=confidence,
                    policy=f"{p}#{s}",
                    baseline=baseline,
                )
                for j, s in enumerate(seeds)
            }
        out[p] = TrainingSeedSummary(
            policy=p,
            training_seeds=seeds,
            seed_means=means,
            sd=float(means.std(ddof=1)) if len(means) > 1 else float("nan"),
            minimum=float(means.min()),
            maximum=float(means.max()),
            n_scenarios=len(common_sorted),
            differences=diffs,
        )
    return out
