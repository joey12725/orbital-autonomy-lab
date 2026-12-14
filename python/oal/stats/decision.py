"""The provisional decision rules, as written in the docs.

docs/network-split.md, "Provisional decision rule":

    In the feasible but stressed scenarios, look for at least five percentage points
    over both local-only and static placement with the lower paired confidence bound
    above zero and no hard violations. For learning, ask for the same margin over the
    strongest local rule or convincingly lower cost at matched service.

docs/policy-comparison.md, primary score:

    Choose the cheapest eligible local policy within a predeclared acceptable loss of
    the best eligible policy. A provisional margin is two percentage points, assessed
    using the paired interval.

How the text is read here:

- "At least five points" is the point estimate of the mean paired difference. "Lower
  paired confidence bound above zero" is the lower edge of the 95% bootstrap interval,
  strictly greater than zero. Both must hold against each control.
- "No hard violations" is a total of zero across the candidate's evaluated episodes.
- The caller restricts the table to the feasible but stressed scenarios before calling.
  These functions do not decide which regimes qualify.
- "Within two points, assessed using the paired interval" is a non-inferiority check:
  the lower bound of ``policy - best`` must be at or above ``-margin``. The best
  eligible policy is the one with the highest mean, and it always qualifies.
- "Convincingly lower cost at matched service" has no numeric definition in the docs.
  :func:`lower_cost_at_matched_service` takes both thresholds as required arguments so
  they must be declared before scoring.
- No rule can pass on fewer than ``min_scenarios`` paired scenarios (default
  :data:`MIN_SCENARIOS`, the 30 paired episodes per condition of docs/network-split.md).
  The percentile bootstrap undercovers at small n: in simulation with normal
  differences a nominal 95% interval covered the true mean in about 75% of samples at
  n = 3, 85% at n = 5, 91% at n = 10 and 94% at n = 30, and at n = 1 it has zero width.
  Below the minimum a rule reports an "at least N paired scenarios" failure instead of
  a result. Size the held-out set with :func:`oal.stats.sample_size.rule_sample_size`,
  which never plans fewer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .paired import DEFAULT_RESAMPLES, PairedDifference, PairedTable, compare_to_baseline

FIVE_POINTS = 5.0
TWO_POINTS = 2.0
MIN_SCENARIOS = 30
INSUFFICIENT = "insufficient scenarios"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RuleOutcome:
    """Whether a candidate meets a rule, with every check and paired difference."""

    rule: str
    candidate: str
    passed: bool
    checks: tuple[Check, ...]
    differences: dict[str, PairedDifference]


def _violations(hard_violations: Mapping[str, float] | float, policy: str) -> float:
    if isinstance(hard_violations, Mapping):
        if policy not in hard_violations:
            raise KeyError(f"no hard-violation count for {policy!r}")
        return float(hard_violations[policy])
    return float(hard_violations)


def _margin_checks(diff: PairedDifference, margin_pp: float) -> list[Check]:
    return [
        Check(
            f"at least {margin_pp:g} points over {diff.baseline}",
            diff.estimate >= margin_pp,
            f"mean paired difference {diff.estimate:+.2f} pp",
        ),
        Check(
            f"lower paired bound above zero vs {diff.baseline}",
            diff.lower > 0,
            f"{diff.confidence:.0%} interval [{diff.lower:+.2f}, {diff.upper:+.2f}] pp",
        ),
    ]


def _violation_check(count: float) -> Check:
    return Check("no hard violations", count == 0, f"{count:g} hard violations")


def _check_minimum(min_scenarios: int) -> None:
    if isinstance(min_scenarios, bool) or not isinstance(min_scenarios, int) or min_scenarios < 2:
        raise ValueError("min_scenarios must be an integer of at least 2")


def sample_check(n: int, min_scenarios: int = MIN_SCENARIOS) -> Check:
    """Enough paired scenarios for the interval to mean what it says."""
    _check_minimum(min_scenarios)
    return Check(
        f"at least {min_scenarios} paired scenarios",
        n >= min_scenarios,
        f"{n} paired scenarios"
        + ("" if n >= min_scenarios else f"; {INSUFFICIENT} for a 95% bootstrap interval"),
    )


def insufficient(outcome: RuleOutcome) -> bool:
    """True when the outcome had fewer paired scenarios than the rule needs. Report it
    as insufficient evidence, not as a failed or passed rule."""
    return any(c.name.endswith("paired scenarios") and not c.passed for c in outcome.checks)


def beats_controls(
    table: PairedTable,
    candidate: str,
    *,
    local_only: str,
    static: str,
    hard_violations: Mapping[str, float] | float,
    margin_pp: float = FIVE_POINTS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    min_scenarios: int = MIN_SCENARIOS,
) -> RuleOutcome:
    """At least ``margin_pp`` over both local-only and static placement, lower paired
    bound above zero against each, no hard violations, and at least ``min_scenarios``
    paired scenarios."""
    diffs = {}
    checks: list[Check] = [sample_check(table.n, min_scenarios)]
    for base in (local_only, static):
        d = compare_to_baseline(
            table,
            base,
            policies=[candidate],
            n_resamples=n_resamples,
            seed=seed,
            confidence=confidence,
        )[candidate]
        diffs[base] = d
        checks += _margin_checks(d, margin_pp)
    checks.append(_violation_check(_violations(hard_violations, candidate)))
    return RuleOutcome(
        "beats local-only and static",
        candidate,
        all(c.passed for c in checks),
        tuple(checks),
        diffs,
    )


def beats_strongest_rule(
    table: PairedTable,
    candidate: str,
    *,
    strongest_rule: str,
    hard_violations: Mapping[str, float] | float,
    margin_pp: float = FIVE_POINTS,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    min_scenarios: int = MIN_SCENARIOS,
) -> RuleOutcome:
    """The same margin over the strongest local rule, for a learned policy.

    ``strongest_rule`` must be fixed on development data before scoring; see
    :func:`strongest_by_mean`.
    """
    d = compare_to_baseline(
        table,
        strongest_rule,
        policies=[candidate],
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )[candidate]
    checks = [sample_check(table.n, min_scenarios), *_margin_checks(d, margin_pp)]
    checks.append(_violation_check(_violations(hard_violations, candidate)))
    return RuleOutcome(
        "beats strongest local rule",
        candidate,
        all(c.passed for c in checks),
        tuple(checks),
        {strongest_rule: d},
    )


def lower_cost_at_matched_service(
    service: PairedTable,
    cost: PairedTable,
    candidate: str,
    *,
    reference: str,
    service_tolerance_pp: float,
    hard_violations: Mapping[str, float] | float,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    cost_units: str = "",
    min_scenarios: int = MIN_SCENARIOS,
) -> RuleOutcome:
    """The alternative learning criterion with declared thresholds.

    Matched service: the paired service interval lies inside
    ``[-service_tolerance_pp, +service_tolerance_pp]``. Lower cost: the upper bound of
    the paired cost difference ``candidate - reference`` is below zero. ``cost`` holds
    per-scenario cost in its own units (it is not rescaled).
    """
    if service.keys != cost.keys:
        raise ValueError("service and cost tables must cover the same scenarios in order")
    ds = compare_to_baseline(
        service,
        reference,
        policies=[candidate],
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )[candidate]
    dc = compare_to_baseline(
        cost,
        reference,
        policies=[candidate],
        scale=1.0,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
        units=cost_units,
    )[candidate]
    checks = [
        sample_check(service.n, min_scenarios),
        Check(
            f"service within ±{service_tolerance_pp:g} points of {reference}",
            -service_tolerance_pp <= ds.lower and ds.upper <= service_tolerance_pp,
            f"interval [{ds.lower:+.2f}, {ds.upper:+.2f}] pp",
        ),
        Check(
            f"cost below {reference}",
            dc.upper < 0,
            f"cost difference {dc.estimate:+.4g} [{dc.lower:+.4g}, {dc.upper:+.4g}] {cost_units}",
        ),
        _violation_check(_violations(hard_violations, candidate)),
    ]
    return RuleOutcome(
        "lower cost at matched service",
        candidate,
        all(c.passed for c in checks),
        tuple(checks),
        {"service": ds, "cost": dc},
    )


def strongest_by_mean(table: PairedTable, rules: Sequence[str]) -> str:
    """The rule with the highest mean. Apply this to development scenarios only and
    freeze the answer before scoring held-out trials. Ties go to the first listed."""
    means = [float(table.column(r).mean()) for r in rules]
    return rules[int(np.argmax(means))]


@dataclass(frozen=True)
class Selection:
    """Result of the cheapest-eligible-within-margin rule."""

    best: str
    chosen: str
    margin_pp: float
    within_margin: dict[str, bool]
    differences: dict[str, PairedDifference]
    costs: dict[str, float]
    excluded: dict[str, str]


def cheapest_within_margin(
    table: PairedTable,
    *,
    costs: Mapping[str, float],
    eligible: Mapping[str, bool],
    hard_violations: Mapping[str, float],
    margin_pp: float = TWO_POINTS,
    policies: Sequence[str] | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    confidence: float = 0.95,
    min_scenarios: int = MIN_SCENARIOS,
) -> Selection:
    """Cheapest eligible policy whose paired loss to the best eligible policy is within
    ``margin_pp``, judged by the lower bound of the paired interval.

    A policy is eligible when ``eligible[p]`` is true (within the onboard budget) and
    it has no hard violations. Hosted references must not be passed as candidates.
    Cost ties go to the higher mean, then to the name. Raises ``ValueError`` with fewer
    than ``min_scenarios`` paired scenarios, where too narrow an interval would let a
    cheaper policy through.
    """
    if not sample_check(table.n, min_scenarios).passed:
        raise ValueError(
            f"{INSUFFICIENT}: {table.n} paired scenarios, the rule needs {min_scenarios}"
        )
    names = list(policies or table.policies)
    excluded: dict[str, str] = {}
    pool = []
    for p in names:
        if not eligible.get(p, False):
            excluded[p] = "outside the onboard budget or not marked eligible"
        elif _violations(hard_violations, p) != 0:
            excluded[p] = "hard violations"
        elif p not in costs or not np.isfinite(costs[p]):
            excluded[p] = "no measured cost"
        else:
            pool.append(p)
    if not pool:
        raise ValueError(f"no eligible policy: {excluded}")
    means = {p: float(table.column(p).mean()) for p in pool}
    best = max(pool, key=lambda p: (means[p], -pool.index(p)))
    diffs = compare_to_baseline(
        table, best, policies=pool, n_resamples=n_resamples, seed=seed, confidence=confidence
    )
    within = {best: True}
    for p, d in diffs.items():
        within[p] = d.lower >= -margin_pp
    qualifying = [p for p in pool if within[p]]
    chosen = min(qualifying, key=lambda p: (float(costs[p]), -means[p], p))
    return Selection(
        best=best,
        chosen=chosen,
        margin_pp=margin_pp,
        within_margin=within,
        differences=diffs,
        costs={p: float(costs[p]) for p in pool},
        excluded=excluded,
    )
