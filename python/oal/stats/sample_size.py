"""Held-out sample sizes from pilot variance.

docs/network-split.md asks for about 30 paired development episodes per condition to
estimate variance, then a held-out set sized from that variance and a predeclared
minimum useful improvement. Two calculations are provided.

**Paired differences.** To detect a mean paired difference of ``delta`` with a two-sided
test at level ``alpha`` and the given power, the normal approximation needs

    n = ((z_{1 - alpha / (2m)} + z_{power}) * sd / delta) ** 2

scenarios, where ``m`` is the number of comparisons sharing ``alpha`` (Bonferroni). The
optional Guenther correction adds ``z_{1 - alpha / (2m)} ** 2 / 2`` to account for using
a t statistic with an estimated standard deviation (Guenther, 1981). The pilot standard
deviation is itself uncertain: with 30 normally distributed pilot differences, a 95%
interval for the true value runs from about 0.80 to 1.34 times the estimate.
``sd_inflation`` lets a plan use a deliberately larger value.

**Success at a contact gap.** The smallest number of scenarios per gap for which a
Bonferroni-adjusted Clopper-Pearson lower limit clears ``target`` with the requested probability when the
true success rate is ``expected``. This is computed exactly from the binomial
distribution, not from an approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

from .gaps import binomial_pmf


def paired_sample_size(
    sd: float,
    min_effect: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    comparisons: int = 1,
    t_correction: bool = True,
) -> int:
    """Scenarios needed to detect ``min_effect`` given per-scenario difference ``sd``.

    ``sd`` and ``min_effect`` share units, for example percentage points.
    """
    if sd < 0 or min_effect <= 0:
        raise ValueError("need sd >= 0 and min_effect > 0")
    if not (0 < alpha < 1 and 0 < power < 1) or comparisons < 1:
        raise ValueError("need 0 < alpha < 1, 0 < power < 1 and comparisons >= 1")
    nd = NormalDist()
    za = nd.inv_cdf(1 - alpha / (2 * comparisons))
    zb = nd.inv_cdf(power)
    n = ((za + zb) * sd / min_effect) ** 2
    if t_correction:
        n += za * za / 2
    return max(2, math.ceil(n - 1e-9))


@dataclass(frozen=True)
class SampleSizePlan:
    n: int
    pilot_n: int
    pilot_mean: float
    pilot_sd: float
    planning_sd: float
    min_effect: float
    alpha: float
    power: float
    comparisons: int


def plan_from_pilot(
    pilot_differences: ArrayLike,
    min_effect: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    comparisons: int = 1,
    sd_inflation: float = 1.0,
    t_correction: bool = True,
) -> SampleSizePlan:
    """Size a held-out set from per-scenario paired differences on pilot scenarios."""
    d = np.asarray(pilot_differences, dtype=float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("need at least two pilot differences")
    if sd_inflation < 1:
        raise ValueError("sd_inflation must be at least 1")
    sd = float(d.std(ddof=1))
    planning = sd * sd_inflation
    n = paired_sample_size(
        planning,
        min_effect,
        alpha=alpha,
        power=power,
        comparisons=comparisons,
        t_correction=t_correction,
    )
    return SampleSizePlan(
        n=n,
        pilot_n=len(d),
        pilot_mean=float(d.mean()),
        pilot_sd=sd,
        planning_sd=planning,
        min_effect=min_effect,
        alpha=alpha,
        power=power,
        comparisons=comparisons,
    )


def success_power(
    n: int, expected: float, target: float, *, gaps: int = 1, confidence: float = 0.95
) -> float:
    """Probability that the Bonferroni-adjusted Clopper-Pearson lower limit with ``n``
    trials is at or above ``target`` when the true rate is ``expected``.

    The lower limit is at or above ``target`` exactly when
    ``P(X >= k | target) <= alpha / (2 * gaps)``, so the power is the probability under
    ``expected`` of reaching the smallest such ``k``.
    """
    half_alpha = (1 - confidence) / max(1, gaps) / 2
    upper_tail = np.cumsum(binomial_pmf(n, target)[::-1])[::-1]  # P(X >= k | target)
    passing = np.flatnonzero(upper_tail <= half_alpha * (1 + 1e-12))
    if len(passing) == 0:
        return 0.0
    return float(binomial_pmf(n, expected)[passing[0] :].sum())


def success_sample_size(
    expected: float,
    target: float,
    *,
    gaps: int = 1,
    confidence: float = 0.95,
    power: float = 0.8,
    n_max: int = 5000,
) -> int | None:
    """Smallest scenarios per gap with ``success_power >= power``. ``None`` if no ``n``
    up to ``n_max`` reaches it, which always happens when ``expected <= target``."""
    if not (0 <= target < 1 and 0 <= expected <= 1):
        raise ValueError("need 0 <= target < 1 and 0 <= expected <= 1")
    if expected <= target:
        return None
    for n in range(1, n_max + 1):
        if success_power(n, expected, target, gaps=gaps, confidence=confidence) >= power:
            return n
    return None
