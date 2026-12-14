"""The worst episodes.

Averages hide starvation. For each policy report the 5th percentile of per-scenario
outcomes and the mean of the bottom 5% of scenarios.

Definitions used here:

- The percentile uses linear interpolation between order statistics (numpy's default,
  Hyndman and Fan type 7). For sorted values ``x[0..n-1]`` the q-quantile sits at
  position ``q * (n - 1)``.
- The bottom fraction contains the ``ceil(fraction * n)`` lowest values, and at least
  one. With 30 scenarios the bottom 5% is the two worst.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .paired import PairedTable


@dataclass(frozen=True)
class TailSummary:
    """Lower tail of one policy's per-scenario outcomes, in reported units."""

    fraction: float
    percentile: float
    bottom_mean: float
    bottom_count: int
    n: int
    worst: float


def worst_tail(values: ArrayLike, fraction: float = 0.05, *, scale: float = 1.0) -> TailSummary:
    """Percentile and bottom-fraction mean of ``scale * values``."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    x = scale * np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    xs = np.sort(x)
    k = max(1, math.ceil(fraction * len(xs) - 1e-12))
    return TailSummary(
        fraction=fraction,
        percentile=float(np.quantile(xs, fraction)),
        bottom_mean=float(xs[:k].mean()),
        bottom_count=k,
        n=len(xs),
        worst=float(xs[0]),
    )


def worst_tails(
    table: PairedTable, fraction: float = 0.05, *, scale: float = 100.0
) -> dict[str, TailSummary]:
    """Tail summary for every policy in a paired table (per scenario, not per job)."""
    return {p: worst_tail(table.column(p), fraction, scale=scale) for p in table.policies}
