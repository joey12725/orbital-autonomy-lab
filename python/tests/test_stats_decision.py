"""Decision rules, sample sizes and training-seed variability."""

import numpy as np
import pytest

from oal.stats import (
    beats_controls,
    beats_strongest_rule,
    cheapest_within_margin,
    lower_cost_at_matched_service,
    paired_sample_size,
    paired_table,
    plan_from_pilot,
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
    assert len(out.checks) == 5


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


def test_success_sample_size_is_smallest_and_matches_simulation():
    n = success_sample_size(0.97, 0.85, gaps=6)
    assert n is not None
    assert success_power(n, 0.97, 0.85, gaps=6) >= 0.8
    assert success_power(n - 1, 0.97, 0.85, gaps=6) < 0.8 or n == 1
    assert success_sample_size(0.8, 0.85) is None
    rng = np.random.default_rng(5)
    from oal.stats import clopper_pearson_interval

    k = rng.binomial(n, 0.97, size=20000)
    lo_by_k, _ = clopper_pearson_interval(np.arange(n + 1), np.full(n + 1, n), 1 - 0.05 / 6)
    lo = lo_by_k[k]
    assert float((lo >= 0.85).mean()) == pytest.approx(
        success_power(n, 0.97, 0.85, gaps=6), abs=0.015
    )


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
