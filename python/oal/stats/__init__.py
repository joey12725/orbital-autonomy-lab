"""Evaluation statistics over whole scenario seeds.

Every function is pure and takes tidy arrays or a mapping of column names to arrays.
The unit of analysis is an independent scenario, never an individual job.

- :mod:`.paired` builds scenario-by-policy tables and paired bootstrap intervals,
  per regime and for a predeclared regime-weighted aggregate.
- :mod:`.tails` reports the worst 5% of scenarios.
- :mod:`.gaps` gives simultaneous success bands across tested contact gaps and the
  longest demonstrated gap.
- :mod:`.decision` applies the provisional decision rules from the docs.
- :mod:`.sample_size` sizes held-out sets from pilot variance, for the whole decision
  rule and for the whole range of tested gaps.
- :mod:`.training` reports training-seed variability separately.
"""

from .decision import (
    INSUFFICIENT,
    MIN_SCENARIOS,
    Check,
    RuleOutcome,
    Selection,
    beats_controls,
    beats_strongest_rule,
    cheapest_within_margin,
    insufficient,
    lower_cost_at_matched_service,
    sample_check,
    strongest_by_mean,
)
from .gaps import (
    DEMONSTRATED,
    NOT_DEMONSTRATED,
    UNCLASSIFIED,
    GapBands,
    GapRange,
    binomial_pmf,
    clopper_pearson_interval,
    longest_demonstrated_gap,
    simultaneous_bands,
    success_counts,
    wilson_interval,
)
from .paired import (
    PairedDifference,
    PairedTable,
    bootstrap_means,
    by_regime,
    check_weights,
    compare_to_baseline,
    paired_difference,
    paired_table,
    regime_weighted_difference,
)
from .sample_size import (
    SampleSizePlan,
    paired_sample_size,
    plan_from_pilot,
    range_power,
    rule_power,
    rule_sample_size,
    success_power,
    success_sample_size,
)
from .tails import TailSummary, worst_tail, worst_tails
from .training import TrainingSeedSummary, training_seed_summary

__all__ = [
    "DEMONSTRATED",
    "INSUFFICIENT",
    "MIN_SCENARIOS",
    "NOT_DEMONSTRATED",
    "UNCLASSIFIED",
    "Check",
    "GapBands",
    "GapRange",
    "PairedDifference",
    "PairedTable",
    "RuleOutcome",
    "SampleSizePlan",
    "Selection",
    "TailSummary",
    "TrainingSeedSummary",
    "beats_controls",
    "beats_strongest_rule",
    "binomial_pmf",
    "bootstrap_means",
    "by_regime",
    "cheapest_within_margin",
    "check_weights",
    "clopper_pearson_interval",
    "compare_to_baseline",
    "insufficient",
    "longest_demonstrated_gap",
    "lower_cost_at_matched_service",
    "paired_difference",
    "paired_sample_size",
    "paired_table",
    "plan_from_pilot",
    "range_power",
    "regime_weighted_difference",
    "rule_power",
    "rule_sample_size",
    "sample_check",
    "simultaneous_bands",
    "strongest_by_mean",
    "success_counts",
    "success_power",
    "success_sample_size",
    "training_seed_summary",
    "wilson_interval",
    "worst_tail",
    "worst_tails",
]
