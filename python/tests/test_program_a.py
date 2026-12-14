"""Experiment A program: families, seed registry, tuning, the decision rule and the report.

Every row here is synthetic test data built in this file, not a result.
"""

import copy
import json

import numpy as np
import pytest

from oal.program import a_families, a_rules
from oal.program import seeds as seedreg
from oal.stats import bootstrap_means

POLICIES = a_rules.load_policies()
REG = seedreg.load()
DEV = list(range(10000, 10012))
EVAL = list(range(100000, 100012))


def rstar_doc(ra_spec=None, rstar="edf_pull"):
    ra = ra_spec or a_rules.grid_specs(POLICIES)[-1][2]
    return {"resource_aware": ra, "rstar": rstar}


def synthetic_rows(seeds, effects, *, drop=(), violations=None, noise=0.05, rng_seed=7):
    """Rows for every policy, condition and parent: split share = base + effect + noise."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for s in seeds:
        base = rng.uniform(0.3, 0.5)
        for f, reg in a_rules.CONDITIONS:
            for p, eff in effects.items():
                if (p, f, reg, s) in drop:
                    continue
                v = float(np.clip(base + eff + rng.normal(0, noise), 0, 1))
                rows.append(
                    {
                        "policy": p,
                        "scenario_family": f,
                        "regime": reg,
                        "seed": s,
                        "split_share": v,
                        "on_time_share": min(1.0, v + 0.05),
                        "uncut_on_time_share": 0.9,
                        "on_time_vs_uncut": v / 0.9,
                        "hard_violations": (violations or {}).get(p, 0),
                        "fallbacks": 0,
                        "value_finished": 10 * v,
                        "value_staged": 9 * v,
                        "value_accepted": 8 * v,
                        "control_bytes": 1000,
                        "duplicate_compute_s": 0.0,
                        "reserve_crossings": 0,
                        "thermal_throttles": 0,
                        "thermal_throttle_s": 0.0,
                    }
                )
    return rows


def six_effects(ra_spec):
    return {
        "local_only": 0.0,
        "static_split": 0.06,
        "greedy_pull": 0.16,
        "edf_pull": 0.17,
        "earliest_delivery": 0.08,
        ra_spec: 0.10,
    }


# ----------------------------------------------------------------------------- inputs


def test_rendered_families_match_the_checked_in_files():
    assert a_families.stale_files() == []
    dev, ev = a_families.render("dev"), a_families.render("eval")
    assert sorted(ev) == sorted(f"eval/{n}" for n in dev) and len(dev) == 3
    for name, text in dev.items():
        assert 'combined = "quarter"' not in text
        assert 'combined = "quarter"' in ev[f"eval/{name}"]
        assert text.count("[[regimes]]") == 12


def test_batch_size_follows_the_protocol():
    assert [a_families.batch_size(m) for m, _ in a_families.CUTS] == [6, 24, 72]


def test_seed_registry_is_disjoint_and_names_the_held_out_namespace():
    small = copy.deepcopy(REG)
    for st in small["stream"]:
        if "max_waves" in st:
            st["max_waves"] = 4
    sizes = seedreg.check(small)
    assert sizes["split_dev"] == 30 and sizes["split_eval"] == 1024
    assert seedreg.namespace_of(REG, 10000) == "split_dev"
    assert seedreg.namespace_of(REG, 100000) == "split_eval"
    assert seedreg.namespace_of(REG, 101024) != "split_eval"
    assert seedreg.is_held_out(REG, "split_eval")
    assert not seedreg.is_held_out(REG, "split_dev")

    bad = copy.deepcopy(small)
    dev = next(e for e in bad["namespace"] if e["name"] == "split_dev")
    dev["stop"] = 100001  # runs into the evaluation namespace
    with pytest.raises(ValueError, match="in both"):
        seedreg.check(bad)


def test_policy_specs_cover_five_fixed_rules_and_the_nine_point_grid():
    fixed = a_rules.fixed_specs(POLICIES)
    assert fixed == ["local_only", "static_split", "greedy_pull", "edf_pull", "earliest_delivery"]
    grid = a_rules.grid_specs(POLICIES)
    assert [(e, t) for e, t, _ in grid] == [(e, t) for e in (0, 1, 4) for t in (0, 1, 4)]
    assert "soc_pen=240" in grid[-1][2] and "temp_pen=240" in grid[-1][2]
    assert a_rules.short_name(grid[-1][2]) == "resource_aware(E4,T4)"
    assert a_rules.protocol_order(POLICIES, grid[0][2])[-1] == grid[0][2]


# ----------------------------------------------------------------------------- statistics


def test_bootstrap_matrix_reproduces_bootstrap_means():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(17, 5))
    a = a_rules.bootstrap_matrix(x, 2000, 20261214)
    b = bootstrap_means(x, 2000, 20261214)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_pairwise_levels_equal_lone_pairwise_calls_exactly():
    # The analysis draws one bootstrap for the adjusted and the marginal pairwise tables; each
    # must equal what a lone call at that level gives, to the last bit.
    rng = np.random.default_rng(4)
    scores = {p: rng.random(23) for p in "abcd"}
    adjusted = 1 - 0.05 / 6
    both = a_rules.pairwise_levels(scores, list("abcd"), 3001, 20261214, (adjusted, 0.95))
    for table, conf in zip(both, (adjusted, 0.95), strict=True):
        assert table == a_rules.pairwise(scores, list("abcd"), 3001, 20261214, conf)


def test_matrix_values_are_cached_copies():
    rows = synthetic_rows(DEV[:3], {"local_only": 0.0})
    m = a_rules.build_matrix(rows, ["local_only"], DEV[:3])
    cond = a_rules.CONDITIONS[0]
    first = m.value("local_only", cond, "split_share", DEV[:3])
    expected = [r["split_share"] for r in rows if (r["scenario_family"], r["regime"]) == cond]
    assert first.tolist() == expected
    first[:] = -1.0  # a caller writing into its array changes nothing for the next caller
    assert m.value("local_only", cond, "split_share", DEV[:3]).tolist() == expected
    assert m.value("local_only", cond, "absent_column", DEV[:3]).tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(KeyError):
        m.value("local_only", cond, "split_share", [DEV[3]])


def test_tuning_breaks_ties_by_lower_penalty_and_rstar_by_protocol_order():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    rows = synthetic_rows(DEV, effects, noise=0.0)
    doc = a_rules.tune(rows, POLICIES, DEV)
    # Every point ties: the zero-penalty point wins, and R* is the first contender.
    assert doc["resource_aware"] == grid[0][2]
    assert doc["rstar"] == "local_only"
    assert len(doc["grid"]) == 9

    effects[grid[4][2]] = 0.2  # E1 T1 now strictly best
    effects["greedy_pull"] = 0.3
    rows = synthetic_rows(DEV, effects, noise=0.0)
    doc = a_rules.tune(rows, POLICIES, DEV)
    assert doc["resource_aware"] == grid[4][2]
    assert doc["rstar"] == "greedy_pull"


def test_tuning_excludes_grid_points_with_hard_violations():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    effects[grid[8][2]] = 0.5
    rows = synthetic_rows(DEV, effects, noise=0.0, violations={grid[8][2]: 1})
    assert a_rules.tune(rows, POLICIES, DEV)["resource_aware"] != grid[8][2]


def test_tuning_refuses_an_incomplete_matrix():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    f, reg = a_rules.CONDITIONS[0]
    rows = synthetic_rows(DEV, effects, drop={("edf_pull", f, reg, DEV[0])})
    with pytest.raises(ValueError, match="missing"):
        a_rules.tune(rows, POLICIES, DEV)


def _diff(a, b, est, lo, hi):
    return a_rules.Diff(a, b, est, lo, hi, 0.99, 100, 1.0)


def test_the_four_part_rule():
    L, S, A, B, C = "local", "static", "a", "b", "c"
    diffs = {
        (L, S): _diff(L, S, -5, -7, -3),
        # a: +10 vs both, clearly positive: eligible and best.
        (A, L): _diff(A, L, 10, 6, 14),
        (A, S): _diff(A, S, 8, 4, 12),
        # b: eligible, close to a (adjusted lower bound -1.5 >= -2): qualifies.
        (B, L): _diff(B, L, 9, 5, 13),
        (B, S): _diff(B, S, 7, 3, 11),
        (B, A): _diff(B, A, -1, -1.5, 0.5),
        # c: gain under 5 pp against static: fails criterion 1.
        (C, L): _diff(C, L, 8, 4, 12),
        (C, S): _diff(C, S, 4, 1, 7),
        (C, A): _diff(C, A, -2, -4, 0),
        (C, B): _diff(C, B, -1, -3, 1),
    }
    means = {A: 0.6, B: 0.59, C: 0.58}
    viols = {A: 0, B: 0, C: 0}
    r = a_rules.qualification(diffs, means, viols, [A, B, C], L, S)
    assert r["best_eligible"] == A
    assert r["qualifying"] == [A, B]
    assert r["checks"][C]["c1_gain_at_least_5"] is False

    # b drifts below the 2 pp non-inferiority margin.
    diffs[(B, A)] = _diff(B, A, -1, -2.5, 0.5)
    assert a_rules.qualification(diffs, means, viols, [A, B, C], L, S)["qualifying"] == [A]

    # A hard violation removes a, and b becomes the best eligible rule.
    viols[A] = 1
    r = a_rules.qualification(diffs, means, viols, [A, B, C], L, S)
    assert r["best_eligible"] == B and r["qualifying"] == [B]
    assert r["checks"][A]["c3_zero_violations"] is False

    # An interval touching zero fails criterion 2; with nobody eligible nothing qualifies.
    diffs[(B, S)] = _diff(B, S, 7, 0.0, 11)
    r = a_rules.qualification(diffs, means, viols, [A, B, C], L, S)
    assert r["best_eligible"] is None and r["qualifying"] == []
    assert r["primary_hypothesis_supported"] is False


def test_mode_reads_the_seed_registry():
    assert a_rules.mode_of(DEV, REG) == a_rules.DEVELOPMENT
    assert a_rules.mode_of(EVAL, REG) == a_rules.EVALUATION
    assert a_rules.mode_of(DEV + EVAL, REG) == a_rules.OTHER
    assert a_rules.mode_of([1000, 1001], REG) == a_rules.OTHER


# ----------------------------------------------------------------------------- analysis


def test_development_analysis_refuses_a_confirmatory_verdict(tmp_path):
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    rows = synthetic_rows(list(range(10000, 10030)), six_effects(ra))
    res = a_rules.analyse(rows, rstar_doc(ra), POLICIES, REG, n_resamples=300, expect="dev")
    s = res["summary"]
    assert s["mode"] == "development" and s["status"] == "development"
    assert s["confirmatory"] is False
    assert s["verdict"].startswith("DEVELOPMENT: no confirmatory verdict")
    assert len(s["pairwise_adjusted"]) == 15
    assert s["bootstrap"]["confidence"] == pytest.approx(1 - 0.05 / 15)
    assert s["bootstrap"]["seed"] == 20261214
    assert "sample_size" in s
    # One aggregate row and 36 condition rows per policy.
    assert len(res["table"]) == 6 * 37
    agg = [r for r in res["table"] if r["condition"].startswith("PRIMARY")]
    assert [r["policy"] for r in agg][:2] == ["local_only", "static_split"]
    cond = [r for r in res["table"] if not r["condition"].startswith("PRIMARY")]
    assert all(r["interval"] == "descriptive marginal 95%" for r in cond)
    assert set(res["figures"]) >= {"fig_a1_vs_local.svg", "fig_a2_finished.svg", "fig_a3_uncut.svg"}
    for svg in res["figures"].values():
        assert svg.startswith("<svg") and "development" in svg.lower()

    a_rules.write_outputs(res, tmp_path, "test")
    assert (tmp_path / "table_a1.csv").read_text().count("\n") == 1 + 6 * 37
    assert json.loads((tmp_path / "summary.json").read_text())["confirmatory"] is False
    assert "DEVELOPMENT" in (tmp_path / "a_report.html").read_text()

    with pytest.raises(ValueError, match="expected eval"):
        a_rules.analyse(rows, rstar_doc(ra), POLICIES, REG, n_resamples=50, expect="eval")


def test_an_incomplete_evaluation_matrix_is_a_pilot_without_a_verdict():
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    f, reg = a_rules.CONDITIONS[5]
    rows = synthetic_rows(EVAL, six_effects(ra), drop={("greedy_pull", f, reg, EVAL[0])})
    s = a_rules.analyse(rows, rstar_doc(ra), POLICIES, REG, n_resamples=100)["summary"]
    assert s["mode"] == "evaluation"
    assert s["status"].startswith("pilot")
    assert s["confirmatory"] is False
    assert s["verdict"].startswith("NO VERDICT")
    # Every planned evaluation parent that is absent counts as missing.
    assert s["parents_planned"] == 1024
    assert s["parents_complete"] == len(EVAL) - 1


def test_a_complete_evaluation_matrix_gives_a_verdict(monkeypatch):
    # Shrink the evaluation namespace to the synthetic parents so the matrix is complete.
    reg = copy.deepcopy(REG)
    ns = next(e for e in reg["namespace"] if e["name"] == "split_eval")
    ns["stop"] = ns["start"] + 40
    seeds = list(range(ns["start"], ns["stop"]))
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    rows = synthetic_rows(seeds, six_effects(ra), noise=0.01)
    s = a_rules.analyse(rows, rstar_doc(ra), POLICIES, reg, n_resamples=500)["summary"]
    assert s["confirmatory"] is True and s["status"] == "confirmatory"
    assert s["verdict"].startswith("QUALIFYING")
    q = s["qualification"]
    assert q["best_eligible"] == "edf_pull"
    assert "greedy_pull" in q["qualifying"] and "earliest_delivery" not in q["qualifying"]


def test_cost_is_read_from_the_run_manifest():
    c = a_rules.cost_from_manifest(
        {"throughput_measured": {"wall_s": 10.0}, "engine_runs": 1000, "workers": 8}, 500
    )
    assert c["worker_seconds_per_engine_run"] == pytest.approx(0.08)
    assert c["worker_seconds_per_scored_row"] == pytest.approx(0.16)
    assert c["label"].startswith("measured")
    assert a_rules.cost_from_manifest(None, 5) is None


def test_role_frequencies_count_each_parent_once():
    parents = [
        {
            "scenario_family": "prereg_a2",
            "seed": s,
            "regime": reg,
            "roles": {
                "holders": ["D"] if s % 2 else ["D", "E", "F"],
                "derated": "E",
                "bridge": "F",
                "returner": "D",
                "interrupted": "E>F" if s % 2 else None,
                "combined": False,
            },
            "draws": {"input_ratio": 5},
        }
        for s in range(4)
        for reg in ("c02_ample", "c10_ample")
    ]
    f = a_rules.role_frequencies(parents)["prereg_a2"]
    assert f["placement"] == {"concentrated": 2, "spread": 2}
    assert f["interrupted"] == {"no": 2, "yes": 2}
    assert f["input_ratio"] == {"5": 4}
