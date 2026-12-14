"""Unassisted success across tested contact gaps.

The headline curve is the probability of unassisted mission success at each tested gap
(0, 10, 30, 60, 120 and 240 minutes in docs/lost-receipt.md). Each scenario at each gap
is one success-or-failure trial.

**Simultaneous bands: Bonferroni-adjusted Clopper-Pearson intervals.** With ``m``
tested gaps and familywise confidence ``1 - alpha``, each gap gets a two-sided exact
binomial (Clopper-Pearson) interval at confidence ``1 - alpha / m``. Each interval
covers its true rate with probability at least ``1 - alpha / m`` for every rate and
sample size, so all ``m`` cover together with probability at least ``1 - alpha``.
Reasons for this choice:

- Success rates near 1 are the interesting case. Wilson score intervals undercover
  there: in the simulation in tests/test_stats_gaps.py (n = 30, six gaps, rates 0.98
  down to 0.3) Bonferroni-Wilson bands covered all six rates in 93% of runs against a
  nominal 95%, and the gap at 0.98 alone in 98.1% against a nominal 99.2%. The exact
  interval does not undercover.
- A bootstrap max-deviation band is degenerate for binary outcomes near the edges: a
  sample with all successes has zero spread and gives a zero-width band.
- Gaps usually reuse the same scenario seeds, so the estimates are dependent. The
  Bonferroni bound holds under any dependence. It is conservative, which errs against
  claiming a longer range.
- Every number can be checked from the counts with a binomial table.

The range rule reads the lower edge of this two-sided band. When replicate runs of one
scenario are averaged, a gap's success count can be fractional; the lower limit then
uses the count rounded down and the upper limit the count rounded up, which only widens
the interval.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

DEMONSTRATED = "demonstrated"
NOT_DEMONSTRATED = "not demonstrated"
UNCLASSIFIED = "unclassified"


def wilson_interval(
    successes: ArrayLike, trials: ArrayLike, confidence: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Wilson score interval, vectorized. ``trials == 0`` gives ``[0, 1]``.

    Kept for comparison and quick checks. The simultaneous bands use
    :func:`clopper_pearson_interval` because Wilson undercovers near rates of 0 and 1.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("need 0 <= successes <= trials")
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, k / n, 0.0)
        z2n = np.where(n > 0, z * z / n, 0.0)
        denom = 1 + z2n
        center = (p + z2n / 2) / denom
        half = (z / denom) * np.sqrt(np.where(n > 0, p * (1 - p) / n + z2n / (4 * n), 0.0))
    # Exact limits at the boundaries: no successes gives 0, all successes gives 1.
    lo = np.where((n > 0) & (k > 0), np.clip(center - half, 0.0, 1.0), 0.0)
    hi = np.where((n > 0) & (k < n), np.clip(center + half, 0.0, 1.0), 1.0)
    return lo, hi


def _log_factorials(n: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])


def binomial_pmf(n: int, p: float) -> np.ndarray:
    """Probabilities of 0..n successes in ``n`` trials with success rate ``p``."""
    k = np.arange(n + 1)
    if p <= 0:
        return (k == 0).astype(float)
    if p >= 1:
        return (k == n).astype(float)
    lf = _log_factorials(n)
    return np.exp(lf[n] - lf[k] - lf[n - k] + k * np.log(p) + (n - k) * np.log1p(-p))


def _bisect(f, target: float, increasing: bool, iterations: int = 60) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        above = f(mid) > target
        if above == increasing:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


@lru_cache(maxsize=65536)
def _cp_lower(k: int, n: int, half_alpha: float) -> float:
    return _bisect(lambda p: binomial_pmf(n, p)[k:].sum(), half_alpha, True)


@lru_cache(maxsize=65536)
def _cp_upper(k: int, n: int, half_alpha: float) -> float:
    return _bisect(lambda p: binomial_pmf(n, p)[: k + 1].sum(), half_alpha, False)


def clopper_pearson_interval(
    successes: ArrayLike, trials: ArrayLike, confidence: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided exact binomial interval, by bisection on the binomial tails.

    The lower limit solves ``P(X >= k | p) = alpha / 2`` and the upper limit solves
    ``P(X <= k | p) = alpha / 2``. ``k = 0`` gives a lower limit of 0 and ``k = n`` an
    upper limit of 1. ``trials == 0`` gives ``[0, 1]``. Fractional counts are rounded
    outward. Accurate to about 1e-15.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    k = np.atleast_1d(np.asarray(successes, dtype=float))
    n = np.atleast_1d(np.asarray(trials, dtype=float))
    k, n = np.broadcast_arrays(k, n)
    if np.any(k < 0) or np.any(k > n) or np.any(n != np.round(n)):
        raise ValueError("need 0 <= successes <= trials and whole trial counts")
    half_alpha = (1 - confidence) / 2
    lo = np.zeros(k.shape)
    hi = np.ones(k.shape)
    for i in np.ndindex(k.shape):
        nn = int(n[i])
        if nn == 0:
            continue
        k_lo = int(np.floor(k[i] + 1e-9))
        k_hi = int(np.ceil(k[i] - 1e-9))
        if k_lo > 0:
            lo[i] = _cp_lower(k_lo, nn, half_alpha)
        if k_hi < nn:
            hi[i] = _cp_upper(k_hi, nn, half_alpha)
    shape = np.broadcast(np.asarray(successes), np.asarray(trials)).shape
    return lo.reshape(shape), hi.reshape(shape)


@dataclass(frozen=True)
class GapBands:
    """Per-gap success counts with simultaneous bands. Arrays share the gap order."""

    gaps: np.ndarray
    successes: np.ndarray
    trials: np.ndarray
    rate: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    familywise_confidence: float
    per_gap_confidence: float
    method: str = "bonferroni-clopper-pearson"


def success_counts(
    gap: ArrayLike,
    success: ArrayLike,
    *,
    key: Sequence[ArrayLike] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count trials and successes per tested gap.

    Without ``key`` every row is one trial. With ``key`` (the scenario key columns),
    rows that share a scenario and a gap are averaged into one trial, so repeated runs
    of one scenario do not inflate the trial count. Returns sorted gaps, successes and
    trials.
    """
    g = np.asarray(gap, dtype=float)
    s = np.asarray(success, dtype=float)
    if g.shape != s.shape or g.ndim != 1:
        raise ValueError("gap and success must be one-dimensional and equal length")
    if np.any((s != 0) & (s != 1)):
        raise ValueError("success must be boolean")
    if key is None:
        gaps = np.unique(g)
        k = np.array([s[g == x].sum() for x in gaps])
        n = np.array([(g == x).sum() for x in gaps], dtype=float)
        return gaps, k, n
    cols = [np.asarray(c, dtype=object) for c in key]
    acc: dict[tuple, list[float]] = {}
    for i in range(len(g)):
        acc.setdefault((g[i], *(c[i] for c in cols)), []).append(s[i])
    gaps = np.unique(g)
    k = np.zeros(len(gaps))
    n = np.zeros(len(gaps))
    pos = {x: j for j, x in enumerate(gaps.tolist())}
    for kk, vals in acc.items():
        j = pos[kk[0]]
        k[j] += float(np.mean(vals))
        n[j] += 1
    return gaps, k, n


def simultaneous_bands(
    gaps: ArrayLike,
    successes: ArrayLike,
    trials: ArrayLike,
    confidence: float = 0.95,
    *,
    family_size: int | None = None,
) -> GapBands:
    """Bonferroni-adjusted Clopper-Pearson intervals across the tested gaps.

    Gaps with zero trials are untested and are removed; by default they do not count
    toward the Bonferroni divisor. ``family_size`` sets the divisor explicitly, for
    example to the union of gaps tested by any policy in one figure, so that every band
    in it has the stated familywise level; it must be at least the number of tested gaps.
    """
    g = np.asarray(gaps, dtype=float)
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    if not (g.shape == k.shape == n.shape) or g.ndim != 1:
        raise ValueError("gaps, successes and trials must be equal-length vectors")
    tested = n > 0
    g, k, n = g[tested], k[tested], n[tested]
    order = np.argsort(g, kind="stable")
    g, k, n = g[order], k[order], n[order]
    if len(np.unique(g)) != len(g):
        raise ValueError("each gap must appear once")
    m = max(1, len(g))
    if family_size is not None:
        if family_size < m:
            raise ValueError(f"family_size {family_size} is below the {m} tested gaps")
        m = int(family_size)
    per_gap = 1 - (1 - confidence) / m
    lo, hi = clopper_pearson_interval(k, n, per_gap)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(n > 0, k / n, np.nan)
    return GapBands(
        gaps=g,
        successes=k,
        trials=n,
        rate=rate,
        lower=lo,
        upper=hi,
        familywise_confidence=confidence,
        per_gap_confidence=per_gap,
    )


@dataclass(frozen=True)
class GapRange:
    """Outcome of the longest-demonstrated-gap rule.

    ``longest`` is the longest tested gap whose lower bound clears the target at that
    gap and at every shorter tested gap, starting at zero; ``None`` means no
    demonstrated range. ``status`` covers tested gaps only.
    """

    longest: float | None
    status: dict[float, str]
    reason: str
    tested: tuple[float, ...] = field(default=())

    def classify(self, duration: float) -> str:
        """Classify a duration. Durations that were not tested stay unclassified,
        including those between two demonstrated gaps."""
        d = float(duration)
        if d not in self.status:
            return UNCLASSIFIED
        return self.status[d]


def longest_demonstrated_gap(
    gaps: ArrayLike,
    lower: ArrayLike,
    target: float | Mapping[float, float] | ArrayLike,
) -> GapRange:
    """Apply the range rule of docs/lost-receipt.md.

    ``lower`` holds the simultaneous lower bounds at the tested ``gaps``. ``target`` is
    one prespecified success target, a mapping from gap to target, or an array aligned
    with ``gaps``. A gap clears when its lower bound is at or above its target. The walk
    starts at gap zero; if zero was not tested or fails, there is no demonstrated range.
    Tested gaps after the first failure are ``not demonstrated`` even if they clear.
    """
    g = np.asarray(gaps, dtype=float)
    lo = np.asarray(lower, dtype=float)
    if g.shape != lo.shape or g.ndim != 1:
        raise ValueError("gaps and lower must be equal-length vectors")
    if isinstance(target, Mapping):
        t = np.array([float(target[float(x)]) if float(x) in target else np.nan for x in g])
        if np.any(np.isnan(t)):
            raise ValueError("target mapping lacks some tested gaps")
    else:
        t = np.broadcast_to(np.asarray(target, dtype=float), g.shape).astype(float)
    order = np.argsort(g, kind="stable")
    g, lo, t = g[order], lo[order], t[order]
    tested = tuple(float(x) for x in g)
    status: dict[float, str] = {}
    if len(g) == 0:
        return GapRange(None, status, "no tested gaps", tested)
    if g[0] != 0:
        for x in g:
            status[float(x)] = NOT_DEMONSTRATED
        return GapRange(None, status, "gap 0 was not tested", tested)
    longest = None
    reason = "every tested gap clears its target"
    failed = False
    for x, b, tt in zip(g, lo, t, strict=True):
        if not failed and b >= tt:
            status[float(x)] = DEMONSTRATED
            longest = float(x)
        else:
            if not failed:
                reason = (
                    f"lower bound {b:.3f} at gap {x:g} is below the target {tt:.3f}"
                    if longest is not None
                    else f"the first tested gap fails: lower bound {b:.3f} < target {tt:.3f}"
                )
            failed = True
            status[float(x)] = NOT_DEMONSTRATED
    return GapRange(longest, status, reason, tested)
