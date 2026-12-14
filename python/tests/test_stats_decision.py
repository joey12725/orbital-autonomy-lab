"""Decision rules, sample sizes and training-seed variability."""

import numpy as np
import pytest

from oal.stats import (
    MIN_SCENARIOS,
    beats_controls,
    beats_strongest_rule,
    cheapest_within_margin,
    insufficient,
    lower_cost_at_matched_service,
    paired_sample_size,
    paired_table,
    plan_from_pilot,
    range_power,
    rule_power,
    rule_sample_size,
    strongest_by_mean,
    success_power,
    success_sample_size,
    training_seed_summary,
)


def table_from(values_by_policy, value="split_share"):
    pol, fam, reg, seed, val = [], [], [], [], []
    for p, vals in values_by_policy.items():
        for s, v in enumerate(vals):
            pol.append(p)
            fam.append("split")
            reg.append("stressed")
            seed.append(s)
            val.append(v)
    cols = {
        "policy": np.array(pol, dtype=object),
        "scenario_family": np.array(fam, dtype=object),
        "regime": np.array(reg, dtype=object),
        "seed": np.array(seed),
        value: np.array(val, dtype=float),
    }
    return paired_table(cols, value)


N = 40
LOCAL = np.linspace(0.40, 0.60, N)
STATIC = LOCAL + 0.01


def test_rules_pass_with_seven_points_and_clean_record():
    t = table_from({"local": LOCAL, "static": STATIC, "rule": LOCAL + 0.08})
    out = beats_controls(
        t, "rule", local_only="local", static="static", hard_violations={"rule": 0}
    )
    assert out.passed
    assert out.differences["local"].estimate == pytest.approx(8.0)
    assert out.differences["static"].estimate == pytest.approx(7.0)
    assert len(out.checks) == 6


def test_rules_fail_on_margin_violation_or_uncertain_bound():
    t = table_from({"local": LOCAL, "static": STATIC, "rule": LOCAL + 0.055})
    out = beats_controls(t, "rule", local_only="local", static="static", hard_violations=0)
    # 5.5 over local-only but only 4.5 over static.
    failed = [c.name for c in out.checks if not c.passed]
    assert failed == ["at least 5 points over static"]
    assert not out.passed

    t2 = table_from({"local": LOCAL, "static": STATIC, "rule": LOCAL + 0.08})
    out2 = beats_controls(t2, "rule", local_only="local", static="static", hard_violations=1)
    assert not out2.passed and [c.name for c in out2.checks if not c.passed] == [
        "no hard violations"
    ]

    # Mean +6 pp but extremely noisy: lower bound falls below zero.
    noise = np.where(np.arange(N) % 2 == 0, 0.5, -0.38)
    t3 = table_from({"local": LOCAL, "static": LOCAL, "rule": LOCAL + noise})
    out3 = beats_controls(t3, "rule", local_only="local", static="static", hard_violations=0)
    assert out3.differences["local"].estimate == pytest.approx(6.0)
    assert out3.differences["local"].lower < 0
    assert not out3.passed


def test_rules_refuse_to_pass_on_too_few_scenarios():
    # One or two scenarios used to pass with a zero-width or undercovering interval.
    for n in (1, 2, 10, MIN_SCENARIOS - 1):
        t = table_from({"local": LOCAL[:n], "static": STATIC[:n], "rule": LOCAL[:n] + 0.10})
        out = beats_controls(t, "rule", local_only="local", static="static", hard_violations=0)
        assert not out.passed
        failed = [c for c in out.checks if not c.passed]
        assert [c.name for c in failed] == [f"at least {MIN_SCENARIOS} paired scenarios"]
        assert "insufficient scenarios" in failed[0].detail
        assert insufficient(out)
        strongest = beats_strongest_rule(t, "rule", strongest_rule="local", hard_violations=0)
        assert not strongest.passed and insufficient(strongest)
        with pytest.raises(ValueError, match="insufficient scenarios"):
            cheapest_within_margin(
                t,
                costs={"local": 1.0, "rule": 2.0},
                eligible={"local": True, "rule": True},
                hard_violations={"local": 0, "rule": 0},
                policies=["local", "rule"],
            )
    t = table_from({"local": LOCAL[:5], "static": STATIC[:5], "rule": LOCAL[:5] + 0.10})
    assert beats_controls(
        t, "rule", local_only="local", static="static", hard_violations=0, min_scenarios=5
    ).passed
    cost = table_from({"rule": np.full(5, 10.0), "local": np.full(5, 7.5)}, value="joules")
    small = lower_cost_at_matched_service(
        table_from({"rule": LOCAL[:5], "local": LOCAL[:5]}),
        cost,
        "local",
        reference="rule",
        service_tolerance_pp=1.0,
        hard_violations=0,
    )
    assert not small.passed and insufficient(small)
    with pytest.raises(ValueError, match="at least 2"):
        beats_controls(
            t, "rule", local_only="local", static="static", hard_violations=0, min_scenarios=1
        )


def test_percentile_bootstrap_undercovers_at_small_n():
    # Why the minimum exists: coverage of a nominal 95% interval for N(0, 10) differences.
    from oal.stats import paired_difference

    rng = np.random.default_rng(1)
    cover = {}
    for n in (5, MIN_SCENARIOS):
        hits = 0
        for r in range(400):
            d = rng.normal(0, 10, size=n)
            res = paired_difference(d, np.zeros(n), scale=1.0, n_resamples=1000, seed=r)
            hits += res.lower <= 0 <= res.upper
        cover[n] = hits / 400
    assert cover[5] < 0.90
    assert cover[MIN_SCENARIOS] >= 0.91


def test_learning_margin_over_strongest_rule():
    t = table_from({"edf": LOCAL + 0.02, "eta": LOCAL + 0.04, "ranker": LOCAL + 0.095})
    strongest = strongest_by_mean(t, ["edf", "eta"])
    assert strongest == "eta"
    out = beats_strongest_rule(t, "ranker", strongest_rule=strongest, hard_violations=0)
    assert out.passed and out.differences["eta"].estimate == pytest.approx(5.5)
    out_low = beats_strongest_rule(t, "eta", strongest_rule="edf", hard_violations=0)
    assert not out_low.passed


def test_lower_cost_at_matched_service():
    service = table_from({"rule": LOCAL, "ranker": LOCAL + 0.005})
    cost = table_from({"rule": np.full(N, 10.0), "ranker": np.full(N, 7.5)}, value="joules")
    out = lower_cost_at_matched_service(
        service,
        cost,
        "ranker",
        reference="rule",
        service_tolerance_pp=1.0,
        hard_violations=0,
        cost_units="J",
    )
    assert out.passed
    assert out.differences["cost"].estimate == pytest.approx(-2.5)
    tight = lower_cost_at_matched_service(
        service,
        cost,
        "ranker",
        reference="rule",
        service_tolerance_pp=0.25,
        hard_violations=0,
    )
    assert not tight.passed


def test_cheapest_within_two_points():
    t = table_from(
        {
            "best": LOCAL + 0.10,
            "near": LOCAL + 0.09,  # exactly -1 pp: within
            "far": LOCAL + 0.05,  # -5 pp: outside
            "cheap_over_budget": LOCAL + 0.10,
            "violator": LOCAL + 0.10,
        }
    )
    sel = cheapest_within_margin(
        t,
        costs={"best": 9.0, "near": 3.0, "far": 1.0, "cheap_over_budget": 0.5, "violator": 0.1},
        eligible={
            "best": True,
            "near": True,
            "far": True,
            "cheap_over_budget": False,
            "violator": True,
        },
        hard_violations={"best": 0, "near": 0, "far": 0, "cheap_over_budget": 0, "violator": 2},
    )
    assert sel.best == "best"
    assert sel.chosen == "near"
    assert sel.within_margin == {"best": True, "near": True, "far": False}
    assert set(sel.excluded) == {"cheap_over_budget", "violator"}


def test_cheapest_uses_the_interval_not_only_the_mean():
    # Mean loss 1 pp, but noisy enough that the lower bound is below -2 pp.
    noise = np.where(np.arange(N) % 2 == 0, 0.06, -0.08)
    t = table_from({"best": LOCAL + 0.1, "noisy": LOCAL + 0.1 + noise})
    sel = cheapest_within_margin(
        t,
        costs={"best": 5.0, "noisy": 1.0},
        eligible={"best": True, "noisy": True},
        hard_violations={"best": 0, "noisy": 0},
    )
    assert sel.differences["noisy"].estimate == pytest.approx(-1.0)
    assert sel.differences["noisy"].lower < -2
    assert sel.chosen == "best"


def test_paired_sample_size_hand_values():
    # ((1.959964 + 0.841621) * 10 / 5)^2 = 31.39 -> 32; Guenther adds 1.92 -> 34.
    assert paired_sample_size(10, 5, t_correction=False) == 32
    assert paired_sample_size(10, 5) == 34
    # Two comparisons: z = 2.241403; ((2.241403 + 0.841621) * 2)^2 = 38.02 -> 39.
    assert paired_sample_size(10, 5, comparisons=2, t_correction=False) == 39
    assert paired_sample_size(0, 5) == 2


def test_plan_from_pilot_and_simulated_power():
    pilot = np.random.default_rng(3).normal(5, 10, size=30)
    plan = plan_from_pilot(pilot, 5.0)
    assert plan.pilot_n == 30
    assert plan.n == paired_sample_size(plan.pilot_sd, 5.0)
    inflated = plan_from_pilot(pilot, 5.0, sd_inflation=1.34)
    assert inflated.n > plan.n
    # Known distribution: with sd 10 and effect 5, n = 34 gives about 80% power for a
    # two-sided t test at 5%.
    rng = np.random.default_rng(11)
    d = rng.normal(5, 10, size=(4000, 34))
    tstat = d.mean(axis=1) / (d.std(axis=1, ddof=1) / np.sqrt(34))
    power = float((tstat > 2.0345).mean())  # t_{0.975, 33}
    assert 0.76 <= power <= 0.86


def test_planning_for_the_rule_not_only_the_lower_bound():
    # Sizing the lower bound alone at a true effect equal to the 5-point margin gives a
    # coin flip for the rule, whatever n is.
    n_old = paired_sample_size(10, 5)
    assert rule_power(n_old, 10, 5.0, 5.0) == pytest.approx(0.5)
    assert rule_power(10 * n_old, 10, 5.0, 5.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="must exceed the margin"):
        rule_sample_size(10, 5.0, 5.0)
    with pytest.raises(ValueError, match="must exceed the margin"):
        plan_from_pilot(np.random.default_rng(3).normal(5, 10, size=30), 5.0, margin=5.0)
    one = rule_sample_size(10, 7.0, 5.0)
    two = rule_sample_size(10, 7.0, 5.0, controls=2)
    assert one >= MIN_SCENARIOS and two > one
    assert rule_power(two, 10, 7.0, 5.0, controls=2) >= 0.8
    assert rule_power(two - 1, 10, 7.0, 5.0, controls=2) < 0.8
    plan = plan_from_pilot(np.random.default_rng(3).normal(7, 10, size=30), 7.0, margin=5.0)
    assert plan.margin == 5.0 and plan.n == rule_sample_size(plan.planning_sd, 7.0, 5.0)


def test_rule_plan_reaches_its_power_in_simulation_of_the_actual_rule():
    # True +7 pp over two correlated controls, sd 10, margin 5: run beats_controls itself.
    n = rule_sample_size(10, 7.0, 5.0, controls=2)
    rng = np.random.default_rng(17)
    cov = np.array([[1.0, 0.5], [0.5, 1.0]]) * 100.0
    reps, passed = 300, 0
    for r in range(reps):
        d = rng.multivariate_normal([7.0, 7.0], cov, size=n) / 100
        t = table_from({"local": -d[:, 0], "static": -d[:, 1], "rule": np.zeros(n)})
        out = beats_controls(
            t,
            "rule",
            local_only="local",
            static="static",
            hard_violations=0,
            n_resamples=1000,
            seed=r,
        )
        passed += out.passed
    assert passed / reps >= 0.78


def test_success_sample_size_per_gap_is_stable_and_matches_simulation():
    n = success_sample_size(0.97, 0.85, gaps=6, rule="gap")
    assert n is not None
    # Every n from the answer up keeps the power; the one before does not.
    assert all(success_power(m, 0.97, 0.85, gaps=6) >= 0.8 for m in range(n, n + 200))
    assert success_power(n - 1, 0.97, 0.85, gaps=6) < 0.8
    # The first n to reach 80% (71) is followed by a dip below it (saw-tooth).
    first = next(m for m in range(1, n) if success_power(m, 0.97, 0.85, gaps=6) >= 0.8)
    assert first < n
    assert success_sample_size(0.8, 0.85) is None
    rng = np.random.default_rng(5)
    from oal.stats import clopper_pearson_interval

    k = rng.binomial(n, 0.97, size=20000)
    lo_by_k, _ = clopper_pearson_interval(np.arange(n + 1), np.full(n + 1, n), 1 - 0.05 / 6)
    lo = lo_by_k[k]
    assert float((lo >= 0.85).mean()) == pytest.approx(
        success_power(n, 0.97, 0.85, gaps=6), abs=0.015
    )


def test_range_plan_demonstrates_the_whole_range_in_simulation():
    from oal.stats import longest_demonstrated_gap, simultaneous_bands

    gaps = [0, 10, 30, 60, 120, 240]
    per_gap = success_sample_size(0.97, 0.85, gaps=6, rule="gap")
    n = success_sample_size(0.97, 0.85, gaps=6)
    assert n > per_gap
    # Per-gap plans fall far short of demonstrating all six gaps together; 71 was the
    # old per-gap answer.
    assert range_power(per_gap, 0.97, 0.85, gaps=6) < 0.6
    assert range_power(71, 0.97, 0.85, gaps=6) < 0.4
    assert all(range_power(m, 0.97, 0.85, gaps=6) >= 0.8 for m in range(n, n + 200))
    rng = np.random.default_rng(8)
    reps, full = 2000, 0
    for _ in range(reps):
        k = rng.binomial(n, 0.97, size=6)
        b = simultaneous_bands(gaps, k, np.full(6, n))
        full += longest_demonstrated_gap(b.gaps, b.lower, 0.85).longest == 240
    assert full / reps == pytest.approx(range_power(n, 0.97, 0.85, gaps=6), abs=0.03)
    assert full / reps >= 0.77
    # Per-gap rates and targets, and the validation of their lengths.
    rates = [0.99, 0.99, 0.98, 0.97, 0.96, 0.95]
    assert success_sample_size(rates, 0.85, gaps=6) is not None
    assert success_sample_size([*rates[:5], 0.85], 0.85, gaps=6) is None
    with pytest.raises(ValueError, match="6 gaps"):
        range_power(50, [0.9, 0.9], 0.85, gaps=6)


def test_training_seed_variability_is_reported_separately():
    rows = []
    # Three training seeds of "ppo" over three scenarios, plus a rule baseline.
    ppo = {1: [0.5, 0.6, 0.7], 2: [0.6, 0.7, 0.8], 3: [0.4, 0.5, 0.6]}
    for ts, vals in ppo.items():
        for s, v in enumerate(vals):
            rows.append(("ppo", ts, s, v))
    for s, v in enumerate([0.5, 0.5, 0.5]):
        rows.append(("rule", None, s, v))
    cols = {
        "policy": np.array([r[0] for r in rows], dtype=object),
        "training_seed": np.array([r[1] for r in rows], dtype=object),
        "scenario_family": np.array(["f"] * len(rows), dtype=object),
        "regime": np.array(["r"] * len(rows), dtype=object),
        "seed": np.array([r[2] for r in rows]),
        "split_share": np.array([r[3] for r in rows]),
    }
    out = training_seed_summary(cols, "split_share", baseline="rule")
    assert set(out) == {"ppo"}
    s = out["ppo"]
    assert s.training_seeds == (1, 2, 3)
    np.testing.assert_allclose(s.seed_means, [60.0, 70.0, 50.0])
    assert s.sd == pytest.approx(10.0)
    assert (s.minimum, s.maximum) == pytest.approx((50.0, 70.0))
    assert s.n_scenarios == 3
    assert s.differences[2].estimate == pytest.approx(20.0)
    assert s.differences[3].estimate == pytest.approx(0.0)
