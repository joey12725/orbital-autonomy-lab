"""Paired tables, bootstrap intervals, regime weights and tails."""

import numpy as np
import pytest

from oal.stats import (
    bootstrap_means,
    by_regime,
    compare_to_baseline,
    paired_difference,
    paired_table,
    regime_weighted_difference,
    worst_tail,
    worst_tails,
)


def tidy(rows):
    return {k: np.array([r[k] for r in rows], dtype=object) for k in rows[0]}


def rows_for(values_by_policy, regimes=None, family="split"):
    rows = []
    for p, vals in values_by_policy.items():
        for s, v in enumerate(vals):
            reg = regimes[s] if regimes is not None else "stressed"
            rows.append(
                {"policy": p, "scenario_family": family, "regime": reg, "seed": s, "split_share": v}
            )
    return tidy(rows)


def test_paired_table_pivots_and_averages_repeated_runs():
    cols = tidy(
        [
            {"policy": "a", "scenario_family": "f", "regime": "r", "seed": 1, "v": 0.2},
            {"policy": "a", "scenario_family": "f", "regime": "r", "seed": 1, "v": 0.4},
            {"policy": "b", "scenario_family": "f", "regime": "r", "seed": 1, "v": 0.5},
            {"policy": "a", "scenario_family": "f", "regime": "r", "seed": 0, "v": 1.0},
            {"policy": "b", "scenario_family": "f", "regime": "r", "seed": 0, "v": 0.0},
        ]
    )
    t = paired_table(cols, "v")
    assert t.policies == ("a", "b")
    assert t.keys == (("f", "r", 0), ("f", "r", 1))
    np.testing.assert_allclose(t.values, [[1.0, 0.0], [0.3, 0.5]])
    np.testing.assert_array_equal(t.runs, [[1, 1], [2, 1]])
    np.testing.assert_allclose(t.difference("a", "b"), [1.0, -0.2])


def test_paired_table_rejects_or_drops_unpaired_scenarios():
    cols = tidy(
        [
            {"policy": "a", "scenario_family": "f", "regime": "r", "seed": 0, "v": 1.0},
            {"policy": "b", "scenario_family": "f", "regime": "r", "seed": 0, "v": 0.0},
            {"policy": "a", "scenario_family": "f", "regime": "r", "seed": 1, "v": 1.0},
        ]
    )
    with pytest.raises(ValueError, match="lack runs"):
        paired_table(cols, "v")
    t = paired_table(cols, "v", incomplete="drop")
    assert t.keys == (("f", "r", 0),)
    assert t.dropped_keys == (("f", "r", 1),)


def test_same_seed_in_two_families_is_two_scenarios():
    cols = rows_for({"a": [1.0], "b": [0.0]}, family="x")
    other = rows_for({"a": [0.0], "b": [1.0]}, family="y")
    merged = {k: np.concatenate([cols[k], other[k]]) for k in cols}
    t = paired_table(merged, "split_share")
    assert t.n == 2


def test_bootstrap_of_two_points_matches_enumeration():
    # Resampled means of {0, 1} are 0, 0.5 and 1 with probabilities 1/4, 1/2, 1/4,
    # so the 2.5th and 97.5th percentiles are 0 and 1 and the mean is near 0.5.
    boot = bootstrap_means([0.0, 1.0], 10_000, seed=3)
    assert set(np.unique(boot)) == {0.0, 0.5, 1.0}
    assert abs((boot == 0.5).mean() - 0.5) < 0.02
    d = paired_difference([0.0, 1.0], [0.0, 0.0], scale=1.0, seed=3)
    assert (d.estimate, d.lower, d.upper) == (0.5, 0.0, 1.0)


def test_constant_difference_has_zero_width_interval_in_points():
    d = paired_difference(np.full(30, 0.8), np.full(30, 0.73))
    assert d.estimate == pytest.approx(7.0)
    assert d.lower == pytest.approx(7.0) and d.upper == pytest.approx(7.0)
    assert d.n == 30 and d.units == "pp"


def test_bootstrap_is_seeded_and_independent_of_other_policies():
    rng = np.random.default_rng(0)
    vals = {p: rng.uniform(size=40) for p in ("base", "x", "y", "z")}
    t_all = paired_table(rows_for(vals), "split_share")
    t_two = paired_table(rows_for({"base": vals["base"], "x": vals["x"]}), "split_share")
    all_d = compare_to_baseline(t_all, "base", seed=11)
    two_d = compare_to_baseline(t_two, "base", seed=11)
    assert all_d["x"] == two_d["x"]
    again = compare_to_baseline(t_all, "base", seed=11)
    assert again == all_d
    other = compare_to_baseline(t_all, "base", seed=12)
    assert other["x"].lower != all_d["x"].lower


def test_bootstrap_block_boundaries_do_not_change_results():
    # n large enough that resamples are drawn in several blocks.
    x = np.random.default_rng(1).normal(size=3000)
    a = bootstrap_means(x, 1000, seed=5)
    b = bootstrap_means(np.stack([x, x], axis=1), 1000, seed=5)
    np.testing.assert_array_equal(a, b[:, 0])


def test_percentile_bootstrap_coverage_on_normal_differences():
    # Known distribution: differences ~ N(2, 10^2), n = 30 scenarios. The nominal 95%
    # percentile interval should cover the true mean about 93-95% of the time.
    rng = np.random.default_rng(2024)
    reps, covered = 400, 0
    for r in range(reps):
        d = rng.normal(2.0, 10.0, size=30)
        res = paired_difference(d, np.zeros(30), scale=1.0, n_resamples=2000, seed=r)
        covered += res.lower <= 2.0 <= res.upper
    assert 0.90 <= covered / reps <= 0.98


def test_interval_width_matches_normal_theory_for_large_n():
    d = np.random.default_rng(7).normal(0.0, 10.0, size=400)
    res = paired_difference(d, np.zeros(400), scale=1.0)
    half = (res.upper - res.lower) / 2
    expected = 1.96 * d.std(ddof=1) / np.sqrt(400)
    assert half == pytest.approx(expected, rel=0.06)


def test_regime_weighted_aggregate_hand_case():
    # Regime "a": constant +2 pp; regime "b": constant +10 pp. Weights 0.75 / 0.25.
    base = np.full(8, 0.5)
    cand = np.concatenate([np.full(5, 0.52), np.full(3, 0.60)])
    regimes = ["a"] * 5 + ["b"] * 3
    t = paired_table(rows_for({"base": base, "cand": cand}, regimes=regimes), "split_share")
    agg = regime_weighted_difference(t, "cand", "base", {"a": 0.75, "b": 0.25})
    assert agg.estimate == pytest.approx(4.0)
    assert agg.lower == pytest.approx(4.0) and agg.upper == pytest.approx(4.0)
    assert agg.n == 8
    per = by_regime(t, "cand", "base")
    assert per["a"].estimate == pytest.approx(2.0)
    assert per["b"].estimate == pytest.approx(10.0)
    # The unweighted pooled mean would be (5*2 + 3*10) / 8 = 5; weights are fixed.
    assert agg.estimate != pytest.approx(5.0)


def test_regime_weights_are_validated_not_renormalized():
    t = paired_table(
        rows_for({"base": [0.1, 0.2], "cand": [0.2, 0.3]}, regimes=["a", "b"]), "split_share"
    )
    with pytest.raises(ValueError, match="sum to"):
        regime_weighted_difference(t, "cand", "base", {"a": 0.5, "b": 0.4})
    with pytest.raises(ValueError, match="without a declared weight"):
        regime_weighted_difference(t, "cand", "base", {"a": 1.0})
    with pytest.raises(ValueError, match="no scenarios"):
        regime_weighted_difference(t, "cand", "base", {"a": 0.5, "b": 0.25, "c": 0.25})
    zero_b = regime_weighted_difference(t, "cand", "base", {"a": 1.0, "b": 0.0})
    assert zero_b.estimate == pytest.approx(10.0)


def test_stratified_bootstrap_spread_combines_regime_variances():
    rng = np.random.default_rng(9)
    n = 200
    da = rng.normal(0, 4, size=n)
    db = rng.normal(0, 8, size=n)
    t = paired_table(
        rows_for(
            {"base": np.zeros(2 * n), "cand": np.concatenate([da, db]) / 100},
            regimes=["a"] * n + ["b"] * n,
        ),
        "split_share",
    )
    agg = regime_weighted_difference(t, "cand", "base", {"a": 0.5, "b": 0.5})
    se = np.sqrt(0.25 * da.var(ddof=1) / n + 0.25 * db.var(ddof=1) / n)
    assert (agg.upper - agg.lower) / 2 == pytest.approx(1.96 * se, rel=0.08)


def test_worst_tail_hand_cases():
    t20 = worst_tail(np.arange(1, 21))
    assert t20.percentile == pytest.approx(1.95)  # position 0.05 * 19 = 0.95
    assert t20.bottom_count == 1 and t20.bottom_mean == 1.0
    t30 = worst_tail(np.arange(30)[::-1])
    assert t30.percentile == pytest.approx(1.45)  # position 0.05 * 29
    assert t30.bottom_count == 2 and t30.bottom_mean == 0.5
    t100 = worst_tail(np.arange(100), scale=2.0)
    assert t100.bottom_count == 5 and t100.bottom_mean == pytest.approx(4.0)
    assert t100.worst == 0.0


def test_worst_tails_per_policy_in_points():
    t = paired_table(rows_for({"a": np.linspace(0, 1, 21), "b": np.full(21, 0.5)}), "split_share")
    tails = worst_tails(t)
    assert tails["a"].percentile == pytest.approx(5.0)
    assert tails["b"].bottom_mean == pytest.approx(50.0)


def shared_seed_table(da, db, regimes=("a", "b"), seeds_b=None):
    """Two regimes; regime b runs ``seeds_b`` (default: the same seeds as regime a)."""
    seeds_b = range(len(db)) if seeds_b is None else seeds_b
    rows = []
    for reg, dd, seeds in ((regimes[0], da, range(len(da))), (regimes[1], db, seeds_b)):
        for s, v in zip(seeds, dd, strict=True):
            rows.append(
                {"policy": "base", "scenario_family": "f", "regime": reg, "seed": s, "v": 0.0}
            )
            rows.append(
                {"policy": "cand", "scenario_family": "f", "regime": reg, "seed": s, "v": v / 100}
            )
    return paired_table(tidy(rows), "v")


def test_shared_seeds_across_regimes_are_resampled_together():
    # The same 40 seeds swept across two regimes with identical differences: the
    # aggregate carries no more information than one regime, so its interval must be as
    # wide as one regime's, and n counts 40 independent scenarios, not 80.
    d = np.random.default_rng(4).normal(3.0, 10.0, size=40)
    t = shared_seed_table(d, d)
    agg = regime_weighted_difference(t, "cand", "base", {"a": 0.5, "b": 0.5})
    one = by_regime(t, "cand", "base")["a"]
    assert agg.n == 40
    assert agg.estimate == pytest.approx(one.estimate)
    assert agg.upper - agg.lower == pytest.approx(one.upper - one.lower, rel=0.08)
    # Distinct seeds per regime keep the stratified bootstrap and its count.
    distinct = shared_seed_table(d, d, seeds_b=range(100, 140))
    agg2 = regime_weighted_difference(distinct, "cand", "base", {"a": 0.5, "b": 0.5})
    assert agg2.n == 80
    assert agg2.upper - agg2.lower < 0.8 * (agg.upper - agg.lower)


def test_shared_seed_aggregate_coverage():
    # Correlated differences (0.64) on 30 shared seeds; nominal 95%.
    rng = np.random.default_rng(3)
    reps, covered = 300, 0
    for r in range(reps):
        z, e1, e2 = rng.normal(size=(3, 30))
        da, db = 10 * (0.8 * z + 0.6 * e1), 10 * (0.8 * z + 0.6 * e2)
        agg = regime_weighted_difference(
            shared_seed_table(da, db),
            "cand",
            "base",
            {"a": 0.5, "b": 0.5},
            n_resamples=2000,
            seed=r,
        )
        covered += agg.lower <= 0 <= agg.upper
    assert covered / reps >= 0.91


def test_partially_shared_seeds_keep_every_regime_in_every_resample():
    rng = np.random.default_rng(6)
    da, db = rng.normal(2, 5, size=30), rng.normal(6, 5, size=20)
    t = shared_seed_table(da, db, seeds_b=range(10, 30))  # seeds 10..29 in both
    agg = regime_weighted_difference(t, "cand", "base", {"a": 0.25, "b": 0.75})
    assert agg.n == 30
    assert agg.estimate == pytest.approx(0.25 * da.mean() + 0.75 * db.mean())
    assert np.isfinite(agg.lower) and agg.lower < agg.estimate < agg.upper
    # A zero-weight regime does not create clusters.
    zero = regime_weighted_difference(t, "cand", "base", {"a": 1.0, "b": 0.0})
    assert zero.n == t.n and zero.estimate == pytest.approx(da.mean())
