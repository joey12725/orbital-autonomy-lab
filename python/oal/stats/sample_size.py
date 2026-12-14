"""Held-out sample sizes from pilot variance.

docs/network-split.md asks for about 30 paired development episodes per condition to
estimate variance, then a held-out set sized from that variance and a predeclared
minimum useful improvement.

**The decision rule.** The provisional rule (:mod:`oal.stats.decision`) passes when the
mean paired difference is at least the margin *and* the lower 95% bound is above zero,
against every control. Sizing only for "lower bound above zero when the true effect is
the margin" is not enough: when the true effect equals the margin the mean falls short
of it about half the time, so the rule passes about half the time whatever ``n`` is.
:func:`rule_sample_size` sizes for the whole rule. It needs an assumed true effect
larger than the margin, and with several controls it asks each comparison for power
``1 - (1 - power) / controls`` so that, by the union bound, the rule passes against all
of them with at least the requested power under any correlation between the
comparisons. It never returns fewer than the rule's minimum number of scenarios.

With ``sd`` the per-scenario standard deviation of the difference and ``q`` the
two-sided t quantile with ``n - 1`` degrees of freedom, the mean is treated as normal
with standard error ``sd / sqrt(n)`` and the rule passes against one control when

    mean >= max(margin, q * sd / sqrt(n)).

**Lower bound only.** :func:`paired_sample_size` is the classical size for detecting a
mean paired difference ``delta`` with a two-sided test at level ``alpha``,

    n = ((z_{1 - alpha / (2m)} + z_{power}) * sd / delta) ** 2,

where ``m`` is the number of comparisons sharing ``alpha`` (Bonferroni). The optional
Guenther correction adds ``z_{1 - alpha / (2m)} ** 2 / 2`` to account for using a t
statistic with an estimated standard deviation (Guenther, 1981). It does not include
the margin; use it only for questions without one. The pilot standard deviation is
itself uncertain: with 30 normally distributed pilot differences, a 95% interval for
the true value runs from about 0.80 to 1.34 times the estimate. ``sd_inflation`` lets a
plan use a deliberately larger value.

**Success across contact gaps.** The range rule (:func:`oal.stats.gaps.
longest_demonstrated_gap`) demonstrates a range only if the Bonferroni-adjusted
Clopper-Pearson lower limit clears the target at every tested gap from zero up.
:func:`range_power` is the probability of that, computed exactly per gap from the
binomial distribution and multiplied across gaps. The product is exact for
independent outcomes at different gaps. Gaps usually reuse scenario seeds; when the
outcomes are positively associated (Harris-FKG) the product is a lower bound, because
clearing a gap is an increasing event in the successes. :func:`success_power` is the
probability for one gap alone. Binomial power is not monotone in ``n``: it saw-tooths,
so a few more scenarios can lower it. :func:`success_sample_size` returns the smallest
``n`` such that every ``n`` from there up to ``n_max`` reaches the requested power.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

from .decision import MIN_SCENARIOS


def _t_quantile(p: float, df: int) -> float:
    """Student t quantile by the Cornish-Fisher expansion (Abramowitz and Stegun
    26.7.5). Within about 0.01 of the exact value for ``df >= 3`` at p = 0.975."""
    z = NormalDist().inv_cdf(p)
    if df <= 0:
        return math.inf
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


def paired_sample_size(
    sd: float,
    min_effect: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    comparisons: int = 1,
    t_correction: bool = True,
) -> int:
    """Scenarios needed for the lower bound to clear zero when the true mean difference
    is ``min_effect``. Ignores any margin on the point estimate: to plan for the
    provisional rule use :func:`rule_sample_size`.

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


def _per_control(value: float | Sequence[float], controls: int, name: str) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)] * controls
    out = [float(v) for v in value]
    if len(out) != controls:
        raise ValueError(f"{name} has {len(out)} values for {controls} controls")
    return out


def rule_power(
    n: int,
    sd: float | Sequence[float],
    true_effect: float | Sequence[float],
    margin: float,
    *,
    alpha: float = 0.05,
    controls: int = 1,
) -> float:
    """Approximate probability that the provisional rule passes with ``n`` scenarios.

    For each control, the probability that the mean paired difference is at least
    ``margin`` and the lower ``1 - alpha`` bound is above zero, given the true mean
    ``true_effect`` and the per-scenario standard deviation ``sd`` (both may be given
    per control). With several controls this returns the union-bound lower limit
    ``1 - sum(1 - p_i)``, which holds under any correlation between the comparisons.
    """
    if n < 2:
        return 0.0
    sds = _per_control(sd, controls, "sd")
    effects = _per_control(true_effect, controls, "true_effect")
    q = _t_quantile(1 - alpha / 2, n - 1)
    nd = NormalDist()
    miss = 0.0
    for s, d in zip(sds, effects, strict=True):
        if s <= 0:
            p = 1.0 if d >= max(margin, 0.0) and d > 0 else 0.0
        else:
            se = s / math.sqrt(n)
            threshold = max(margin, q * se)
            p = 1 - nd.cdf((threshold - d) / se)
        miss += 1 - p
    return max(0.0, 1 - miss)


def rule_sample_size(
    sd: float | Sequence[float],
    true_effect: float | Sequence[float],
    margin: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    controls: int = 1,
    min_scenarios: int = MIN_SCENARIOS,
    n_max: int = 1_000_000,
) -> int:
    """Smallest number of paired scenarios for which the provisional rule passes with
    at least ``power`` (see :func:`rule_power`), and never fewer than ``min_scenarios``.

    ``true_effect`` is the improvement assumed to be real, not the margin: it must
    exceed ``margin`` against every control, or the rule passes at most about half the
    time and no ``n`` reaches the requested power.
    """
    if not (0 < alpha < 1 and 0 < power < 1) or controls < 1:
        raise ValueError("need 0 < alpha < 1, 0 < power < 1 and controls >= 1")
    effects = _per_control(true_effect, controls, "true_effect")
    if any(d <= margin for d in effects):
        raise ValueError(
            f"the assumed true effect {effects} must exceed the margin {margin:g}: at a "
            "true effect equal to the margin the mean reaches it only about half the time"
        )
    if any(s < 0 for s in _per_control(sd, controls, "sd")):
        raise ValueError("need sd >= 0")
    # The power rises with n (both the margin term and the bound term), so bisect.
    lo, hi = 1, 2
    while rule_power(hi, sd, true_effect, margin, alpha=alpha, controls=controls) < power:
        lo, hi = hi, hi * 2
        if hi > n_max:
            raise ValueError(f"no n up to {n_max} reaches power {power}")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rule_power(mid, sd, true_effect, margin, alpha=alpha, controls=controls) >= power:
            hi = mid
        else:
            lo = mid
    return max(hi, min_scenarios)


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
    margin: float | None = None


def plan_from_pilot(
    pilot_differences: ArrayLike,
    min_effect: float,
    *,
    margin: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    comparisons: int = 1,
    sd_inflation: float = 1.0,
    t_correction: bool = True,
    min_scenarios: int = MIN_SCENARIOS,
) -> SampleSizePlan:
    """Size a held-out set from per-scenario paired differences on pilot scenarios.

    With ``margin`` (for example 5 points for the provisional rule) the plan is
    :func:`rule_sample_size` with ``min_effect`` as the assumed true effect, which must
    exceed the margin, and ``comparisons`` as the number of controls. Without it the
    plan is :func:`paired_sample_size`, which ignores the margin.
    """
    d = np.asarray(pilot_differences, dtype=float)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("need at least two pilot differences")
    if sd_inflation < 1:
        raise ValueError("sd_inflation must be at least 1")
    sd = float(d.std(ddof=1))
    planning = sd * sd_inflation
    if margin is None:
        n = paired_sample_size(
            planning,
            min_effect,
            alpha=alpha,
            power=power,
            comparisons=comparisons,
            t_correction=t_correction,
        )
    else:
        n = rule_sample_size(
            planning,
            min_effect,
            margin,
            alpha=alpha,
            power=power,
            controls=comparisons,
            min_scenarios=min_scenarios,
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
        margin=margin,
    )


def _log_factorials(n: int) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])


def _pmf(n: int, p: float, lf: np.ndarray) -> np.ndarray:
    k = np.arange(n + 1)
    if p <= 0:
        return (k == 0).astype(float)
    if p >= 1:
        return (k == n).astype(float)
    return np.exp(lf[n] - lf[k] - lf[n - k] + k * np.log(p) + (n - k) * np.log1p(-p))


def _gap_power(n: int, expected: float, target: float, half_alpha: float, lf: np.ndarray) -> float:
    upper_tail = np.cumsum(_pmf(n, target, lf)[::-1])[::-1]  # P(X >= k | target)
    passing = np.flatnonzero(upper_tail <= half_alpha * (1 + 1e-12))
    if len(passing) == 0:
        return 0.0
    return float(_pmf(n, expected, lf)[passing[0] :].sum())


def _half_alpha(gaps: int, confidence: float) -> float:
    if gaps < 1 or not 0 < confidence < 1:
        raise ValueError("need gaps >= 1 and 0 < confidence < 1")
    return (1 - confidence) / gaps / 2


def success_power(
    n: int, expected: float, target: float, *, gaps: int = 1, confidence: float = 0.95
) -> float:
    """Probability that the Bonferroni-adjusted Clopper-Pearson lower limit with ``n``
    trials is at or above ``target`` at one gap when the true rate is ``expected``.

    The lower limit is at or above ``target`` exactly when
    ``P(X >= k | target) <= alpha / (2 * gaps)``, so the power is the probability under
    ``expected`` of reaching the smallest such ``k``. This is one gap; the range rule
    needs every gap, see :func:`range_power`.
    """
    return _gap_power(n, expected, target, _half_alpha(gaps, confidence), _log_factorials(n))


def _per_gap(value: float | Sequence[float], gaps: int, name: str) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)] * gaps
    out = [float(v) for v in value]
    if len(out) != gaps:
        raise ValueError(f"{name} has {len(out)} values for {gaps} gaps")
    return out


def range_power(
    n: int,
    expected: float | Sequence[float],
    target: float | Sequence[float],
    *,
    gaps: int,
    confidence: float = 0.95,
) -> float:
    """Probability that every one of ``gaps`` tested gaps clears its target, so that
    the full tested range is demonstrated, with ``n`` scenarios per gap.

    ``expected`` and ``target`` are one value for every gap or one per gap in order.
    Exact per gap; the product across gaps assumes independent outcomes and is a lower
    bound when outcomes at different gaps are positively associated.
    """
    exp = _per_gap(expected, gaps, "expected")
    tgt = _per_gap(target, gaps, "target")
    ha = _half_alpha(gaps, confidence)
    lf = _log_factorials(n)
    out = 1.0
    cache: dict[tuple[float, float], float] = {}
    for e, t in zip(exp, tgt, strict=True):
        if (e, t) not in cache:
            cache[(e, t)] = _gap_power(n, e, t, ha, lf)
        out *= cache[(e, t)]
    return out


def success_sample_size(
    expected: float | Sequence[float],
    target: float | Sequence[float],
    *,
    gaps: int = 1,
    confidence: float = 0.95,
    power: float = 0.8,
    n_max: int = 2000,
    rule: str = "range",
) -> int | None:
    """Scenarios per gap for the range rule.

    ``rule="range"`` (default) plans for demonstrating every tested gap together
    (:func:`range_power`); ``rule="gap"`` for one gap alone (:func:`success_power`,
    ``expected`` and ``target`` scalars). Returns the smallest ``n`` such that every
    ``n`` up to ``n_max`` reaches ``power``, because binomial power saw-tooths and the
    first ``n`` to reach it can be followed by ones that do not. ``None`` if ``n_max``
    itself falls short, which always happens when some expected rate is at or below
    its target.
    """
    if rule not in ("range", "gap"):
        raise ValueError("rule must be 'range' or 'gap'")
    exp = _per_gap(expected, gaps, "expected") if rule == "range" else [float(expected)]
    tgt = _per_gap(target, gaps, "target") if rule == "range" else [float(target)]
    if not all(0 <= t < 1 for t in tgt) or not all(0 <= e <= 1 for e in exp):
        raise ValueError("need 0 <= target < 1 and 0 <= expected <= 1")
    if any(e <= t for e, t in zip(exp, tgt, strict=True)):
        return None
    ha = _half_alpha(gaps, confidence)
    lf = _log_factorials(n_max)
    pairs = sorted(set(zip(exp, tgt, strict=True)))
    counts = {pair: sum(1 for x in zip(exp, tgt, strict=True) if x == pair) for pair in pairs}
    answer = None
    # Walk down from n_max; the answer is the last n before the first shortfall.
    for n in range(n_max, 0, -1):
        p = 1.0
        for pair in pairs:
            p *= _gap_power(n, pair[0], pair[1], ha, lf) ** counts[pair]
            if p < power:
                break
        if p < power:
            break
        answer = n
    return answer
