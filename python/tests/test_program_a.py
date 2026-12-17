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
BUILD = "b" * 64
FAMILY_DIGEST = {f: f"eval-digest-{f}" for f in a_rules.FAMILIES}


def rstar_doc(ra_spec=None, rstar="edf_pull"):
    ra = ra_spec or a_rules.grid_specs(POLICIES)[-1][2]
    return {"resource_aware": ra, "rstar": rstar, "rstar_as_run": rstar}


def canonical(spec):
    """A stand-in for the registry's canonical spelling: every knob listed, here a suffix."""
    return spec.replace("]", ",stale=0]") if "[" in spec else spec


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
                if reg.endswith("_impossible"):
                    v = 0.0  # the scoring floor: nothing can return
                rows.append(
                    {
                        "policy": p,
                        "policy_revision": f"{POLICIES['rules_revision']}:{canonical(p)}",
                        "scenario_family": f,
                        "regime": reg,
                        "seed": s,
                        # Provenance as the sweep writes it: matched draws across policies,
                        # one build, one fingerprint per family and policy.
                        "exogenous_digest": f"exo-{f}-{reg}-{s}",
                        "family_digest": FAMILY_DIGEST[f],
                        "binary_sha256": BUILD,
                        "run_fingerprint": f"fp-{BUILD[:8]}-{f}-{p}",
                        "split_share": v,
                        "on_time_share": min(1.0, v + 0.05),
                        "uncut_on_time_share": 0.9,
                        "on_time_vs_uncut": v / 0.9,
                        "hard_violations": (violations or {}).get(p, 0),
                        "fallbacks": 0,
                        "offered_value": 10.0,
                        "value_finished": 10 * v,
                        "value_staged": 9 * v,
                        "value_staged_by_deadline": 9 * v,
                        "value_accepted": 8 * v,
                        "value_accepted_staged_after_cut": 0.0,
                        "on_time_value": min(10.0, 10 * v + 0.5),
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


def test_the_exploratory_forecast_families_are_the_development_families_on_ample_conditions():
    dev, ex = a_families.render("dev"), a_families.render_explore()
    assert len(ex) == 6
    for variant, (_, setting) in a_families.EXPLORE.items():
        mine = {k: v for k, v in ex.items() if k.startswith(f"explore_{variant}_")}
        assert len(mine) == 3
        for name, text in mine.items():
            assert text.startswith("# EXPLORATORY")
            assert text.count("[[regimes]]") == 3 and text.count("_ample") == 3
            assert setting in text
            # The development base, unchanged, then the one treatment setting.
            src = dev[f"prereg-{name.removesuffix('.toml').rsplit('_', 1)[1]}.toml"]
            base = src.split("[base]\n", 1)[1].split("\n[[regimes]]", 1)[0]
            assert base in text
    # Every exploratory regime is an ample regime of its development family.
    for name, text in ex.items():
        src = dev[f"prereg-{name.removesuffix('.toml').rsplit('_', 1)[1]}.toml"]
        for line in text.splitlines():
            if line.startswith("set = "):
                assert line in src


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


def test_tuning_filters_violations_on_the_nine_primary_conditions_only():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    effects[grid[8][2]] = 0.5
    rows = synthetic_rows(DEV, effects, noise=0.0)
    stressed = next(c for c in a_rules.CONDITIONS if c not in a_rules.PRIMARY)
    for r in rows:
        if r["policy"] == grid[8][2] and (r["scenario_family"], r["regime"]) == stressed:
            r["hard_violations"] = 1
    doc = a_rules.tune(rows, POLICIES, DEV)
    assert doc["resource_aware"] == grid[8][2]
    g = doc["grid"][8]
    assert g["hard_violations"] == 0
    assert g["hard_violations_all_conditions"] == len(DEV)


def test_the_frozen_rstar_is_the_full_spec_the_engine_ran():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    effects[grid[4][2]] = 0.6
    rows = synthetic_rows(DEV, effects, noise=0.0)
    doc = a_rules.tune(rows, POLICIES, DEV)
    assert doc["rstar_as_run"] == grid[4][2]
    assert doc["rstar"] == canonical(grid[4][2]) != grid[4][2]
    assert doc["resource_aware_canonical"] == doc["rstar"]
    assert doc["rules_revision"] == POLICIES["rules_revision"]
    assert all(c["canonical"] == canonical(c["spec"]) for c in doc["contenders"])

    # Rows of another rules revision, or one policy run under two spellings, are refused.
    old = copy.deepcopy(rows)
    for r in old:
        r["policy_revision"] = "rules/0:" + r["policy_revision"].partition(":")[2]
    with pytest.raises(ValueError, match="rules revision"):
        a_rules.tune(old, POLICIES, DEV)
    mixed = copy.deepcopy(rows)
    next(r for r in mixed if r["policy"] == "edf_pull")["policy_revision"] += "+x"
    with pytest.raises(ValueError, match="one policy_revision"):
        a_rules.tune(mixed, POLICIES, DEV)


def test_tuning_refuses_an_incomplete_matrix():
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    f, reg = a_rules.CONDITIONS[0]
    rows = synthetic_rows(DEV, effects, drop={("edf_pull", f, reg, DEV[0])})
    with pytest.raises(ValueError, match="missing"):
        a_rules.tune(rows, POLICIES, DEV)


def test_tuning_one_parent_is_refused_because_sizing_needs_two(tmp_path, capsys):
    """run_a.sh dev --parents 1 crashed in the sizing step (the standard deviation of one
    parent's difference is NaN). The tune command now refuses plainly, exit 2."""
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.1 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.1 for _, _, spec in grid})
    rows = synthetic_rows(DEV[:1], effects)
    with pytest.raises(ValueError, match="needs at least two parents; this run has 1"):
        a_rules.tune(rows, POLICIES, DEV[:1])
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "rstar.json"
    assert a_rules.main(["tune", "--rows", str(path), "--out", str(out)]) == 2
    assert "a_rules tune: the development sizing needs at least two parents" in (
        capsys.readouterr().err
    )
    assert not out.exists()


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


def test_the_funnel_refuses_rows_written_before_the_attempt_linked_funnel():
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    rows = synthetic_rows(list(range(10000, 10004)), six_effects(ra))
    for r in rows:
        del r["value_staged_by_deadline"]
    with pytest.raises(ValueError, match="predates the attempt-linked funnel"):
        a_rules.analyse(rows, rstar_doc(ra), POLICIES, REG, n_resamples=50)


def test_the_funnel_nests_and_late_staging_is_shown_separately():
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    seeds = list(range(10000, 10010))
    rows = synthetic_rows(seeds, six_effects(ra))
    res = a_rules.analyse(rows, rstar_doc(ra), POLICIES, REG, n_resamples=100)
    fc = res["summary"]["funnel_check"]
    assert fc["nested_by_cut_end"] and fc["nested_through_deadline"]
    assert fc["rows_checked"] == 6 * 36 * len(seeds)
    assert {
        "fig_a2_finished.svg",
        "fig_a2_staged.svg",
        "fig_a2_staged_by_deadline.svg",
        "fig_a2_accepted.svg",
        "fig_a2_on_time.svg",
    } <= set(res["figures"])
    assert "not a funnel stage" in res["figures"]["fig_a2_on_time.svg"].lower()
    agg = [r for r in res["table"] if r["condition"].startswith("PRIMARY")]
    for r in agg:
        assert r["accepted_share"] <= r["staged_by_deadline_share"] <= r["finished_share"]
        assert r["staged_share"] <= r["staged_by_deadline_share"]

    # An accepted result first staged after the cut end: staged by the cut end no longer
    # holds the accepted value, the check says so, the figure says so, and credit is kept.
    late = copy.deepcopy(rows)
    r0 = next(r for r in late if r["policy"] == "edf_pull")
    r0["value_staged"] = r0["value_accepted"] - 1.0
    r0["value_accepted_staged_after_cut"] = 1.0
    res2 = a_rules.analyse(late, rstar_doc(ra), POLICIES, REG, n_resamples=100)
    fc2 = res2["summary"]["funnel_check"]
    assert not fc2["nested_by_cut_end"] and fc2["nested_through_deadline"]
    assert fc2["rows_accepted_staged_after_cut"] == 1
    assert "NOT NESTED" in res2["figures"]["fig_a2_staged.svg"]
    acc = {r["policy"]: r["accepted_share"] for r in agg}
    acc2 = {
        r["policy"]: r["accepted_share"]
        for r in res2["table"]
        if r["condition"].startswith("PRIMARY")
    }
    assert acc2 == acc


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


def evaluation_fixture(n_eval=40):
    """A complete held-out matrix on a shrunken evaluation namespace, with everything the
    verdict gates read: the frozen choice tuned on all 30 development parents (with its
    sizing), the freeze record holding the build, the run directory's binding and the sweep's
    run manifest naming the frozen evaluation family files."""
    from oal.program import freeze as fz

    reg = copy.deepcopy(REG)
    ns = next(e for e in reg["namespace"] if e["name"] == "split_eval")
    ns["stop"] = ns["start"] + n_eval
    seeds = list(range(ns["start"], ns["stop"]))
    grid = a_rules.grid_specs(POLICIES)
    effects = {p: 0.0 for p in a_rules.fixed_specs(POLICIES)}
    effects.update({spec: 0.05 for _, _, spec in grid})
    effects.update({"static_split": 0.06, "greedy_pull": 0.16, "edf_pull": 0.17})
    effects["earliest_delivery"] = 0.08
    effects[grid[-1][2]] = 0.10
    dev = synthetic_rows(list(range(10000, 10030)), effects, noise=0.03, rng_seed=3)
    doc = a_rules.tune(dev, POLICIES, list(range(10000, 10030)))
    ra = doc["resource_aware"]
    rows = synthetic_rows(seeds, six_effects(ra), noise=0.01)
    files = {}
    for f in a_rules.FAMILIES:
        files.update(
            fz.tree_hash(
                a_rules.REPO, f"scenarios/families/prereg-a/eval/{f.replace('_', '-')}.toml"
            )
        )
    freeze = {
        "schema": "oal.program.freeze/1",
        "mode": "eval",
        "frozen": True,
        "git_revision": "c" * 40,
        "fingerprint": "f" * 64,
        "binaries_sha256": {"oal": BUILD},
        "frozen_files": files,
    }
    binding = {"fingerprint": freeze["fingerprint"], "mode": "eval"}
    run_manifest = {
        "families": [
            {
                "name": f,
                "digest": FAMILY_DIGEST[f],
                "path": str(
                    a_rules.REPO
                    / "scenarios/families/prereg-a/eval"
                    / f"{f.replace('_', '-')}.toml"
                ),
            }
            for f in a_rules.FAMILIES
        ]
    }
    return {
        "rows": rows,
        "rstar_doc": doc,
        "reg": reg,
        "freeze": freeze,
        "binding": binding,
        "run_manifest": run_manifest,
    }


def analyse_fixture(fx, n_resamples=300):
    return a_rules.analyse(
        fx["rows"],
        fx["rstar_doc"],
        POLICIES,
        fx["reg"],
        n_resamples=n_resamples,
        freeze=fx["freeze"],
        binding=fx["binding"],
        run_manifest=fx["run_manifest"],
    )["summary"]


def test_a_complete_evaluation_matrix_passing_every_gate_gives_a_verdict():
    fx = evaluation_fixture()
    s = analyse_fixture(fx, n_resamples=500)
    gates = {g["gate"]: g["status"] for g in s["gates"]}
    assert gates == {
        "complete_matrix": "pass",
        "development_matrix": "pass",
        "g1_matched_draws": "pass",
        "g1_distinct_parents": "pass",
        "impossible_floor": "pass",
        "frozen_choice": "pass",
        "one_build": "pass",
        "frozen_families": "pass",
        "underpowered_declared": "pass",
    }
    assert s["confirmatory"] is True and s["status"] == "confirmatory"
    assert s["verdict"].startswith("QUALIFYING")
    # The underpowered declaration frozen from the development sizing is printed with it.
    assert "Declared before opening" in s["verdict"]
    assert s["sample_size_declared"] == fx["rstar_doc"]["sample_size"]
    q = s["qualification"]
    assert q["best_eligible"] == "edf_pull"
    assert "greedy_pull" in q["qualifying"] and "earliest_delivery" not in q["qualifying"]


def _set(rows, key, value, where=lambda r: True):
    for r in rows:
        if where(r):
            r[key] = value(r) if callable(value) else value


BREAKS = {
    # The reviewer's reproduction: impossible-return rows near 0.4.
    "impossible_floor": lambda fx: _set(
        fx["rows"], "split_share", 0.4, lambda r: r["regime"].endswith("_impossible")
    ),
    # Every policy saw its own exogenous draws.
    "g1_matched_draws": lambda fx: _set(
        fx["rows"], "exogenous_digest", lambda r: f"{r['exogenous_digest']}-{r['policy']}"
    ),
    # Every parent drew the same scenario.
    "g1_distinct_parents": lambda fx: _set(
        fx["rows"], "exogenous_digest", lambda r: f"{r['scenario_family']}-{r['regime']}"
    ),
    # Half the rows from another build.
    "one_build": lambda fx: _set(
        fx["rows"], "binary_sha256", "e" * 64, lambda r: r["seed"] % 2 == 0
    ),
    # The development family variants (no combined test-only configuration).
    "frozen_families": lambda fx: _set(
        fx["rows"], "family_digest", lambda r: "dev-variant-" + r["scenario_family"]
    ),
    # Rows of a rules revision older than the frozen choice.
    "frozen_choice": lambda fx: _set(
        fx["rows"], "policy_revision", lambda r: "rules/1:" + r["policy_revision"].split(":")[1]
    ),
    # A choice frozen from a partial development run.
    "development_matrix": lambda fx: fx["rstar_doc"]["seeds"].update(
        list=fx["rstar_doc"]["seeds"]["list"][:10]
    ),
}


@pytest.mark.parametrize("gate", sorted(BREAKS))
def test_a_failed_gate_makes_the_held_out_run_invalid_without_a_verdict(gate):
    fx = evaluation_fixture()
    BREAKS[gate](fx)
    s = analyse_fixture(fx, n_resamples=100)
    status = {g["gate"]: g["status"] for g in s["gates"]}
    assert status[gate] == "fail", s["gates"]
    assert s["confirmatory"] is False
    assert s["status"].startswith("invalid:") and gate in s["status"]
    assert s["verdict"].startswith("NO VERDICT: invalid") and "QUALIFYING" not in s["verdict"]


def test_the_build_must_be_the_one_the_evaluation_freeze_holds():
    fx = evaluation_fixture()
    fx["freeze"]["binaries_sha256"]["oal"] = "a" * 64
    s = analyse_fixture(fx, n_resamples=100)
    assert s["status"].startswith("invalid: one_build") and not s["confirmatory"]
    fx = evaluation_fixture()
    fx["freeze"].update(mode="dev", frozen=False)
    s = analyse_fixture(fx, n_resamples=100)
    assert "evaluation freeze of a clean tree" in s["status"] and not s["confirmatory"]
    fx = evaluation_fixture()
    fx["binding"]["fingerprint"] = "0" * 64
    s = analyse_fixture(fx, n_resamples=100)
    assert "bound to another freeze record" in s["status"] and not s["confirmatory"]
    # Read from the development family files instead of the frozen evaluation ones.
    fx = evaluation_fixture()
    for f in fx["run_manifest"]["families"]:
        f["path"] = f["path"].replace("/eval/", "/")
    s = analyse_fixture(fx, n_resamples=100)
    assert s["status"].startswith("invalid: frozen_families") and not s["confirmatory"]


@pytest.mark.parametrize("missing", ["freeze", "binding", "run_manifest", "sample_size"])
def test_a_gate_that_cannot_be_evaluated_withholds_the_confirmatory_label(missing):
    fx = evaluation_fixture()
    if missing == "sample_size":
        del fx["rstar_doc"]["sample_size"]
    else:
        fx[missing] = None
    s = analyse_fixture(fx, n_resamples=100)
    assert any(g["status"] == "not evaluated" for g in s["gates"])
    assert s["confirmatory"] is False
    assert s["status"].startswith("not confirmatory: gate(s) not evaluated")
    assert s["verdict"].startswith("NO VERDICT") and "QUALIFYING" not in s["verdict"]


def test_the_frozen_choice_carries_the_development_sizing():
    doc = evaluation_fixture()["rstar_doc"]
    ss = doc["sample_size"]
    assert ss["allocation"] == 1024
    assert isinstance(ss["underpowered"], bool)
    assert set(ss["per_policy"]) == {
        c["spec"] for c in doc["contenders"] if c["spec"] not in ("local_only", "static_split")
    }


def test_exploratory_rows_are_labelled_and_summarised_by_variant_and_shift():
    ra = a_rules.grid_specs(POLICIES)[-1][2]
    order = a_rules.protocol_order(POLICIES, ra)
    rows, parents = [], []
    for seed, ppm in ((10000, -200000), (10001, 0), (10002, 200000)):
        for variant in ("shift", "omit"):
            fam = f"explore_{variant}_a1"
            parents.append(
                {
                    "scenario_family": fam,
                    "regime": "c02_ample",
                    "seed": seed,
                    "draws": {"forecast_shift_ppm": ppm if variant == "shift" else 0},
                }
            )
            for p in order:
                share = 0.0 if variant == "omit" else 0.5 + ppm / 1e6
                rows.append(
                    {
                        "policy": p,
                        "scenario_family": fam,
                        "regime": "c02_ample",
                        "seed": seed,
                        "split_share": share,
                        "on_time_share": share,
                    }
                )
    labelled, summary = a_rules.explore(rows, parents, order)
    assert all(r["study_status"] == "exploratory" for r in labelled)
    assert summary["label"].startswith("exploratory")
    assert "routing limitation" in summary["variants"]["omit"]["note"]
    e = summary["variants"]["shift"]["policies"]["edf_pull"]
    assert e["rows"] == 3 and e["mean_split_share"] == pytest.approx(0.5)
    assert e["by_shift_ppm"]["200000"]["mean_split_share"] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="not an exploratory"):
        a_rules.explore([{**rows[0], "scenario_family": "prereg_a1"}], parents, order)


def test_cost_is_read_from_the_run_manifest():
    c = a_rules.cost_from_manifest(
        {"throughput_measured": {"wall_s": 10.0}, "engine_runs": 1000, "workers": 8}, 500
    )
    assert c["worker_seconds_per_engine_run"] == pytest.approx(0.08)
    assert c["worker_seconds_per_scored_row"] == pytest.approx(0.16)
    assert c["label"].startswith("measured")
    assert a_rules.cost_from_manifest(None, 5) is None
    # A resumed sweep: each finished invocation is costed once; an unfinished one is not.
    inv = [
        {"stop_utc": "x", "wall_s": 10.0, "workers": 4, "engine_runs": 100, "rows_written": 50},
        {"stop_utc": "y", "wall_s": 5.0, "workers": 8, "engine_runs": 100, "rows_written": 50},
        {"start_utc": "z", "workers": 8},
    ]
    c = a_rules.cost_from_manifest({"invocations": inv}, 100)
    assert c["worker_seconds"] == pytest.approx(80.0)
    assert c["worker_seconds_per_engine_run"] == pytest.approx(0.4)
    assert c["worker_seconds_per_scored_row"] == pytest.approx(0.8)
    assert c["invocations"] == 2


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
