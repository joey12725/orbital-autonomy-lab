"""Experiment C analysis and pipeline (oal.program.c_judgment).

Synthetic numbers here are test fixtures only; no result is pinned. The native tests run
`oal-judgment` when it is built (OAL_JUDGMENT_BIN, or CARGO_TARGET_DIR/release) and skip
otherwise."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from oal.program import c_judgment as c

REPO = Path(__file__).resolve().parents[2]


def test_cell_weights_are_the_protocol_weights():
    assert len(c.CELLS) == 8
    assert sum(c.WEIGHTS.values()) == pytest.approx(1.0)
    assert c.WEIGHTS["age2-adv_empty-act_empty"] == pytest.approx(0.225)
    assert c.WEIGHTS["age2-adv_empty-act_busy"] == pytest.approx(0.025)
    assert c.WEIGHTS["age90-adv_busy-act_empty"] == pytest.approx(0.125)
    assert set(c.STALE_MISLEADING) == {"age90-adv_empty-act_busy", "age90-adv_busy-act_empty"}
    assert set(c.FRESH_ACCURATE) == {"age2-adv_empty-act_empty", "age2-adv_busy-act_busy"}


def test_split_and_demo_cells_are_keyed_and_follow_their_rates():
    ps = range(10**6, 10**6 + 20000)
    assert c.split_of(12345) == c.split_of(12345)
    frac = Counter(c.split_of(p) for p in ps)
    assert frac["train"] / 20000 == pytest.approx(0.7, abs=0.02)
    assert frac["test"] / 20000 == pytest.approx(0.15, abs=0.02)
    cells = Counter(c.demo_cell(p) for p in ps)
    for cell, w in c.WEIGHTS.items():
        assert cells[cell] / 20000 == pytest.approx(w, abs=0.015)


def test_age_specs_match_the_rust_names():
    assert [c.age_spec(b) for b in c.AGE_GRID_MILLI] == [
        "edf_pull_age[b=0]",
        "edf_pull_age[b=0.5]",
        "edf_pull_age[b=1]",
        "edf_pull_age[b=2]",
    ]


def _row(parent, cell, rules, shares, menu=("run_local", "offer:D", "offer:F", "defer")):
    return {
        "parent": parent,
        "cell": cell,
        "focal": {"menu": list(menu)},
        "rules": rules,
        "outcomes": {
            str(i): [
                {
                    "salt": 0,
                    "share": s,
                    "equal_share": s,
                    "focal_qualifying": 1.0,
                    "hard_violations": 0,
                }
            ]
            for i, s in enumerate(shares)
        },
    }


def test_age_selection_breaks_ties_toward_the_smaller_penalty_and_records_rstar_parity():
    rows = []
    for cell in c.CELLS:
        rules = {c.age_spec(b): (2 if b < 1000 else 1) for b in c.AGE_GRID_MILLI}
        rules["edf_pull"] = 2
        rows.append(_row(1, cell, rules, [0.5, 0.9, 0.9, 0.1]))
    comp = c.age_comparison(rows, "edf_pull")
    assert comp["selected"] == "edf_pull_age[b=0]"  # all four tie
    assert comp["zero_penalty_reproduces_rstar"]
    assert not comp["age_capable"]


def test_abstention_resolves_to_defer():
    r = _row(1, c.CELLS[0], {}, [0.1, 0.2, 0.3, 0.4])
    assert c.resolve_choice(r, -1) == 3
    assert c.outcome(r, c.resolve_choice(r, -1)) == pytest.approx(0.4)


def test_threshold_choice_follows_the_ruling_order():
    def t(s, m, tr, mean, viol=0, fb=0.0):
        return {
            "std_max": s,
            "margin_min": m,
            "trouble_max": tr,
            "mean_share": mean,
            "violations": viol,
            "fallback_rate": fb,
        }

    table = [
        t(0.1, 0.0, 1.0, 0.99, viol=1),  # best mean but violates
        t(0.1, 0.0, 0.25, 0.90, fb=0.2),
        t(0.05, 0.01, 0.25, 0.90, fb=0.1),  # same mean, less fallback
        t(0.025, 0.0, 1.0, 0.90, fb=0.1),  # same mean and fallback, smaller std_max
        t(0.025, 0.01, 0.1, 0.80),
    ]
    got = c.choose_threshold(table)
    assert (got["std_max"], got["margin_min"], got["trouble_max"]) == (0.025, 0.0, 1.0)
    assert len(c.GRID) == 18 and len(set(c.GRID)) == 18


def test_an_empty_eligible_grid_blocks_c():
    """Ruling A: among triples with zero violations only; when none is free of violations C is
    blocked, never resolved by taking the least-violating triple."""
    table = [
        {
            "std_max": s,
            "margin_min": m,
            "trouble_max": t,
            "mean_share": 0.9,
            "violations": 1,
            "fallback_rate": 0.0,
        }
        for s, m, t in c.GRID
    ]
    with pytest.raises(c.Blocked, match="empty eligible grid"):
        c.choose_threshold(table)
    table[7]["violations"] = 0
    assert c.choose_threshold(table) is table[7]


def _tab(parents, gain_stale):
    """policy -> parent -> cell -> share: the ranker gains `gain_stale` in stale misleading
    cells only; its ablations equal the rule."""
    rule = {p: {cell: 0.8 for cell in c.CELLS} for p in parents}
    full = {
        p: {cell: 0.8 + (gain_stale if cell in c.STALE_MISLEADING else 0) for cell in c.CELLS}
        for p in parents
    }
    return {"ranker_full": full, "ranker_no_fresh": rule, "ranker_no_msgs": rule, "rstar_age": rule}


def test_contrasts_average_the_two_mismatch_directions_and_weight_cells():
    parents = list(range(20))
    vals = c.contrast_values(_tab(parents, 0.2), parents, "rstar_age")
    # Two stale misleading cells of weight 0.125 each: 0.25 x 20 points = 5 points weighted.
    assert vals["c1_full_minus_rule_weighted"] == pytest.approx(np.full(20, 5.0))
    assert vals["c4_full_minus_rule_stale_misleading"] == pytest.approx(np.full(20, 20.0))
    assert vals["c5_advantage_stale_misleading_minus_fresh_accurate"] == pytest.approx(
        np.full(20, 20.0)
    )


def _ci(est, lo, hi):
    return {"estimate": est, "lower": lo, "upper": hi}


ALL_MET = {
    "exact_coverage": True,
    "no_fresh_valid": True,
    "no_msgs_valid": True,
    "record_blind_to_actual_load": True,
    "age_capable_comparator": True,
    "learner_lock_verified": True,
}
NO_VOID = dict.fromkeys(c.CONTRAST_POLICIES, False)


def _f_corpus(**over):
    """A training-corpus provenance that meets ruling A (a fixture: no such corpus exists)."""
    d = {
        "source": c.F_CORPUS_SOURCE,
        "f_corpus_manifest_sha256": "ab" * 32,
        "f_production": True,
        "f_tier": "full",
        "f_audited": True,
        "f_judgment_stratum": True,
        "training_decisions": c.REGISTERED_TRAINING_DECISIONS,
        "validation_decisions": c.REGISTERED_VALIDATION_DECISIONS,
        "strata": ["A1", "A2", "A3", "judgment"],
        "learner_lock_sha256": "cd" * 32,
    }
    return d | over


def _unavailable(reading, *why):
    """An invalid or incomplete comparison reads "unavailable" with its reasons: neither
    "five-point gain excluded" nor "five-point gain not excluded"."""
    assert reading not in c.VERDICTS and reading.startswith(f"{c.UNAVAILABLE} ("), reading
    for w in why:
        assert w in reading, (w, reading)
    return True


def test_ruling_d_excludes_only_strictly_below_five_points_with_every_requirement():
    """A valid comparison reads "five-point gain excluded" or "five-point gain not excluded".
    The gain is excluded only when the upper endpoint of weighted full minus R*age is strictly
    below +5 with every requirement met and contrast 1 not void; a large positive estimate or
    an upper endpoint at exactly +5 reads "not excluded"; any unmet requirement, a void or a
    missing contrast 1 reads "unavailable" with its reasons."""
    others = {k: _ci(0.5, -1.0, 2.0) for k in c.CONTRAST_POLICIES if k != c.C1}
    assert c.VERDICTS == ("five-point gain excluded", "five-point gain not excluded")
    ex = c.exclusion({c.C1: _ci(1.0, -2.0, 4.99), **others}, ALL_MET, NO_VOID)
    assert ex["reading"] == c.EXCLUDED and ex["c1_upper_strictly_below_five"]
    for ci1 in (_ci(1.0, -2.0, 5.0), _ci(8.0, 6.0, 10.0), _ci(3.0, 1.5, 5.01)):
        assert c.exclusion({c.C1: ci1, **others}, ALL_MET, NO_VOID)["reading"] == c.NOT_EXCLUDED
    for k in ALL_MET:
        ex = c.exclusion({c.C1: _ci(1.0, -2.0, 4.0), **others}, ALL_MET | {k: False}, NO_VOID)
        assert _unavailable(ex["reading"], "requirements not met: " + k) and ex["unmet"] == [k]
    ex = c.exclusion({c.C1: _ci(1.0, -2.0, 4.0), **others}, ALL_MET, NO_VOID | {c.C1: True})
    assert _unavailable(ex["reading"], "contrast 1 is void")
    # A void contrast other than 1 is published as void but does not decide the reading.
    ex = c.exclusion(
        {c.C1: _ci(1.0, -2.0, 4.0), **others},
        ALL_MET,
        NO_VOID | {"c2_full_minus_no_fresh_weighted": True},
    )
    assert ex["reading"] == c.EXCLUDED and ex["void"]["c2_full_minus_no_fresh_weighted"]
    assert _unavailable(c.exclusion(others, ALL_MET, NO_VOID)["reading"], "not computed")
    # A void contrast 1 without an interval (a rejected or errored cell) names why it is void.
    ex = c.exclusion(others, ALL_MET, NO_VOID | {c.C1: True}, {c.C1: ["rejected: test"]})
    assert _unavailable(ex["reading"], "contrast 1 is void: rejected: test")
    assert "not computed" not in ex["reading"]
    # The verdict: development and pilot runs have none; a scored run has one of the two.
    ok = c.exclusion({c.C1: _ci(1.0, -2.0, 4.0), **others}, ALL_MET, NO_VOID)
    assert c.verdict("dev", 1024, ok, _f_corpus()).startswith("no verdict")
    assert c.verdict("eval", 512, ok, _f_corpus()).startswith("no verdict: pilot")
    private = c.private_corpus(100, {"train": 70, "dev": 15})
    assert c.verdict("eval", 1024, ok, private).startswith("no verdict: pilot")
    for over in (
        {"f_production": False},
        {"f_tier": "half"},
        {"f_audited": False},
        {"f_judgment_stratum": False},
        {"f_corpus_manifest_sha256": None},
        {"training_decisions": 1792},
        {"validation_decisions": 384},
        {"strata": ["A1", "A2", "judgment"]},
        {"learner_lock_sha256": None},
    ):
        assert c.verdict("eval", 1024, ok, _f_corpus(**over)).startswith("no verdict"), over
    assert c.verdict("eval", 1024, ok, _f_corpus()) == c.EXCLUDED
    bad = c.exclusion({c.C1: _ci(1.0, -2.0, 6.0), **others}, ALL_MET, NO_VOID)
    assert c.verdict("eval", 1024, bad, _f_corpus()) == c.NOT_EXCLUDED
    assert _unavailable(c.verdict("eval", 1024, {"reading": "anything else"}, _f_corpus()))
    gone = c.exclusion({c.C1: _ci(1.0, -2.0, 4.0), **others}, ALL_MET, NO_VOID | {c.C1: True})
    assert c.verdict("eval", 1024, gone, _f_corpus()) == gone["reading"]
    for split, n in (("dev", 128), ("eval", 1024), ("eval", 256)):
        assert c.study_status(split, n, private) == "pilot"
    assert c.study_status("dev", 128, _f_corpus(f_production=False)) == "development"
    assert c.study_status("eval", 512, _f_corpus()) == "pilot"
    assert c.study_status("eval", 1024, _f_corpus()) == "scored"


def test_containment_within_two_points_is_described_only_when_the_whole_interval_fits():
    ci = {
        c.C1: _ci(0.2, -1.9, 2.0),
        "c2_full_minus_no_fresh_weighted": _ci(0.0, -2.01, 1.0),
        "c3_full_minus_no_msgs_weighted": _ci(0.0, -1.0, 2.01),
    }
    ex = c.exclusion(ci, ALL_MET, NO_VOID)
    assert ex["within_two_points"] == {
        c.C1: True,
        "c2_full_minus_no_fresh_weighted": False,
        "c3_full_minus_no_msgs_weighted": False,
    }
    assert "within [-2, +2]" in ex["c1_reading"]
    ex = c.exclusion({c.C1: _ci(0.2, -2.5, 1.0)}, ALL_MET, NO_VOID)
    assert "[-2, +2]" not in ex["c1_reading"]


def _synthetic_run(n_parents=12, seeds=c.TRAIN_SEEDS):
    """Synthetic eval rows and policy rows covering every parent, cell, counted policy and seed
    and the plain R* reference (fixtures; no result): the ranker gains in stale misleading
    cells."""
    menu = ["run_local", "offer:D", "offer:F", "defer"]
    rules = {c.age_spec(b): (1 if b else 2) for b in c.AGE_GRID_MILLI}
    rules |= {"edf_pull": 2, "local_only": 0, "greedy_pull": 1}
    rows, prows = [], []
    rng = np.random.default_rng(1)
    for p in range(n_parents):
        for cell in c.CELLS:
            age, adv, act = c.parse_cell(cell)
            shares = [0.7, 0.8 + 0.05 * (not act), 0.75 + 0.1 * act, 0.6]
            r = _row(300000 + p, cell, rules, shares, menu)
            r["focal"]["record_digest"] = {
                "full": f"{age}{adv}",
                "no_fresh": f"{adv}",
                "no_msgs": f"{age}",
            }
            rows.append(r)
            for name in (*c.RULE_POLICIES, c.REFERENCE_POLICY):
                prows.append(c._policy_row(r, name, None, None, r["rules"][c.age_spec(500)]))
            for t in c.TREATMENTS:
                for seed in seeds:
                    pick = 1 + int(rng.random() < 0.5)
                    prows.append(c._policy_row(r, f"ranker_{t}", t, seed, pick))
    return rows, prows


def _synthetic_analysis(
    split="eval",
    corpus=None,
    prows=None,
    lock_verified=True,
    rows=None,
    age_over=None,
    registered_parents=None,
):
    rows0, prows0 = _synthetic_run()
    prows = prows0 if prows is None else prows
    corpus = corpus or c.private_corpus(1000, {"train": 700, "dev": 150})
    th = {
        t: {
            "std_max": 0.025,
            "margin_min": 0.0,
            "trouble_max": 0.1,
            "mean_share": 0.9,
            "violations": 0,
            "fallback_rate": 0.0,
        }
        for t in c.TREATMENTS
    }
    extra = {"rstar_age": c.age_comparison(rows0, "edf_pull")}
    extra["rstar_age"]["age_capable"] = True
    extra["rstar_age"] |= age_over or {}
    return c.analyse(
        rows0 if rows is None else rows,
        prows,
        split,
        "rstar_age",
        {},
        th,
        None,
        {"decisions": 0},
        {"threads": 1, "evaluation": {"episode_runs": 384}},
        extra,
        corpus,
        lock_verified=lock_verified,
        registered_parents=registered_parents,
    )


def test_every_table_reads_pilot_and_the_report_says_what_the_rankers_were_trained_on():
    """A development pilot on private demonstrations: the analysis and report.md label every
    table pilot, describe the private set as such and say what ruling A requires instead; no
    verdict is drawn on any split."""
    for split in ("eval", "dev"):
        a = _synthetic_analysis(split)
        assert a["study_status"] == "pilot"
        assert a["training_corpus"]["source"] == c.PRIVATE_SOURCE and a["corpus_blockers"]
        for name in (
            "contrasts",
            "contrasts_equal_value",
            "contrasts_uniform_cells",
            "policies",
            "equal_value_policies",
            "per_seed",
            "thresholds",
        ):
            assert a[name] and all(v["study_status"] == "pilot" for v in a[name].values()), name
        assert a["headroom"]["study_status"] == "pilot"
        assert a["verdict"].startswith("no verdict")
        text = c.render(a)
        assert "protocol's demonstrations" not in text and "protocol run" not in text
        assert "study_status: **pilot**" in text
        assert "private Experiment C demonstration set" in text and "development pilot" in text
        assert "3,584" in text and "768" in text and "learner_lock.json" in text
        assert "pilot estimate; no verdict" in text
        table_rows = [
            ln
            for ln in text.splitlines()
            if ln.startswith("| ") and not ln.startswith(("| Contrast |", "| Policy |", "| Spec |"))
        ]
        assert table_rows and all(ln.endswith("| pilot |") for ln in table_rows)


def test_the_rendered_report_and_analysis_carry_no_affirmative_or_causal_wording():
    from test_c_fit import FORBIDDEN

    for split, corpus in (("eval", _f_corpus()), ("dev", None)):
        a = _synthetic_analysis(split, corpus)
        for text in (c.render(a).lower(), json.dumps(a, default=c._json_default).lower()):
            assert not [w for w in FORBIDDEN if w in text]
        assert a["verdict"] in c.VERDICTS or a["verdict"].startswith("no verdict")


def test_policy_outcomes_are_counted_apart_from_physical_runs_and_plain_rstar_is_outside():
    a = _synthetic_analysis("eval", _f_corpus())
    assert a["coverage"]["exact"] and a["coverage"]["counted_policies"] == 15
    assert (
        a["counts"]["policy_outcomes"] == a["counts"]["registered_policy_outcomes"] == 12 * 8 * 15
    )
    assert a["counts"]["reference_outcomes"] == 12 * 8
    assert a["counts"]["physical_runs"] == 384
    assert c.REFERENCE_POLICY in a["policies"]
    text = c.render(a)
    assert "plain R*, reference outside the 15" in text


def test_exclusion_needs_exact_coverage_and_an_invalid_simulation_voids_its_contrast():
    """Every parent, cell, policy and training seed exactly once; a missing or duplicated
    policy outcome or a missing seed withholds even an exclusion, and a hard violation in a
    compared policy voids that contrast."""
    _rows, prows = _synthetic_run()
    full = _synthetic_analysis("eval", _f_corpus(), prows)
    assert full["exclusion_rule"]["requirements"]["exact_coverage"]
    cases = {
        "missing": [p for i, p in enumerate(prows) if i != 5],
        "duplicate": [*prows, prows[3]],
        "seed": [p for p in prows if p.seed != 2103],
        "reference": [p for p in prows if p.policy != c.REFERENCE_POLICY],
    }
    for name, pr in cases.items():
        a = _synthetic_analysis("eval", _f_corpus(), pr)
        if name == "reference":
            assert not a["coverage"]["reference_rstar_complete"]
            continue
        assert not a["exclusion_rule"]["requirements"]["exact_coverage"], name
        assert _unavailable(a["exclusion_rule"]["reading"], "exact_coverage"), name
        assert a["verdict"].startswith(("unavailable (", "no verdict")), name
    bad = [
        c.replace(p, hard_violations=1) if p.policy == "ranker_full" and p.parent == 300003 else p
        for p in prows
    ]
    a = _synthetic_analysis("eval", _f_corpus(), bad)
    assert a["exclusion_rule"]["void"][c.C1] and a["hard_violations_by_policy"]["ranker_full"]
    assert _unavailable(a["exclusion_rule"]["reading"], "hard violations in ranker_full")
    bad = [
        c.replace(p, hard_violations=1)
        if p.policy == "ranker_no_msgs" and p.parent == 300003
        else p
        for p in prows
    ]
    void = _synthetic_analysis("eval", _f_corpus(), bad)["exclusion_rule"]["void"]
    assert void == NO_VOID | {"c3_full_minus_no_msgs_weighted": True}
    a = _synthetic_analysis("eval", _f_corpus(), prows, lock_verified=False)
    assert a["exclusion_rule"]["unmet"] == ["learner_lock_verified"]


def test_the_registered_interval_is_the_two_sided_99_percent_paired_bootstrap():
    """Section 4 under ruling D: two-sided 99% percentile intervals (the 0.005 and 0.995
    quantiles) of 50,000 paired-parent bootstrap resamples, PCG64 seeded 20261214. Pinned
    literally, so no edit of the constants or the level passes."""
    from oal.stats.paired import bootstrap_means

    assert (c.RESAMPLES, c.BOOT_SEED, c.CONFIDENCE) == (50_000, 20261214, 0.99)
    rng = np.random.default_rng(7)
    x = rng.normal(1.0, 3.0, 40)
    y = rng.normal(-0.5, 2.0, 40)
    got = c.intervals({"a": x, "b": y})
    boot = bootstrap_means(np.column_stack([x, y]), 50_000, 20261214)
    lo, hi = np.quantile(boot, [0.005, 0.995], axis=0)
    for i, k in enumerate(("a", "b")):
        assert got[k]["lower"] == pytest.approx(lo[i], rel=1e-12, abs=1e-12), k
        assert got[k]["upper"] == pytest.approx(hi[i], rel=1e-12, abs=1e-12), k
        assert got[k]["estimate"] == pytest.approx(np.mean((x, y)[i]))
        assert got[k]["n"] == 40 and got[k]["confidence"] == 0.99
    # Contrasts on different parent counts: each exactly as a lone call on its own parents.
    per = c.intervals({"a": x, "short": y[:30]})
    assert per["a"] == got["a"]
    lone = bootstrap_means(y[:30], 50_000, 20261214)
    assert (per["short"]["lower"], per["short"]["upper"]) == pytest.approx(
        tuple(np.quantile(lone, [0.005, 0.995])), rel=1e-12, abs=1e-12
    )
    assert c.intervals({"empty": np.asarray([])}) == {}


def _independent_contrasts(prows, parents, rule="rstar_age"):
    """Contrasts 1-5 and the uniform-cell 1-3 recomputed from the policy rows: training seeds
    averaged within parent and cell, the section 4 weights for 1-3, plain means of the
    mismatch cells for 4 and 5."""
    w = {}
    for cell in c.CELLS:
        age, adv, act = c.parse_cell(cell)
        acc = 0.9 if age == 2 else 0.5
        w[cell] = (acc if adv == act else 1 - acc) / 4
    acc = {}
    for p in prows:
        acc.setdefault((p.policy, p.parent, p.cell), []).append(p.share)
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    stale = [x for x in c.CELLS if x.startswith("age90") and ("adv_busy" in x) != ("act_busy" in x)]
    fresh = [x for x in c.CELLS if x.startswith("age2") and ("adv_busy" in x) == ("act_busy" in x)]

    def wt(pol, p):
        return sum(w[x] * m[(pol, p, x)] for x in c.CELLS)

    def un(pol, p):
        return np.mean([m[(pol, p, x)] for x in c.CELLS])

    def mean(pol, p, cells):
        return np.mean([m[(pol, p, x)] for x in cells])

    out = {
        c.C1: [wt("ranker_full", p) - wt(rule, p) for p in parents],
        "c2_full_minus_no_fresh_weighted": [
            wt("ranker_full", p) - wt("ranker_no_fresh", p) for p in parents
        ],
        "c3_full_minus_no_msgs_weighted": [
            wt("ranker_full", p) - wt("ranker_no_msgs", p) for p in parents
        ],
        "c4_full_minus_rule_stale_misleading": [
            mean("ranker_full", p, stale) - mean(rule, p, stale) for p in parents
        ],
        "c5_advantage_stale_misleading_minus_fresh_accurate": [
            (mean("ranker_full", p, stale) - mean(rule, p, stale))
            - (mean("ranker_full", p, fresh) - mean(rule, p, fresh))
            for p in parents
        ],
        "c1_full_minus_rule_uniform": [un("ranker_full", p) - un(rule, p) for p in parents],
    }
    return {k: 100 * float(np.mean(v)) for k, v in out.items()}


def test_contrasts_average_the_seeds_within_parent_and_cell_and_weight_contrast_1():
    """Seeds averaged within parent and cell (never one seed), contrast 1 on the section 4
    weights (never uniform), on a fixture where the seeds and the cells differ."""
    rows, prows = _synthetic_run()
    seeds_differ = {(p.parent, p.cell): set() for p in prows if p.policy == "ranker_full"}
    for p in prows:
        if p.policy == "ranker_full":
            seeds_differ[(p.parent, p.cell)].add(p.share)
    assert any(len(v) > 1 for v in seeds_differ.values())
    a = _synthetic_analysis("eval", _f_corpus(), prows)
    want = _independent_contrasts(prows, sorted({r["parent"] for r in rows}))
    for k, v in a["contrasts"].items():
        assert v["estimate"] == pytest.approx(want[k], abs=1e-9), k
    uni = a["contrasts_uniform_cells"]["c1_full_minus_rule_uniform"]["estimate"]
    assert uni == pytest.approx(want["c1_full_minus_rule_uniform"], abs=1e-9)
    assert abs(uni - want[c.C1]) > 1e-3  # the weights matter on this fixture
    first_seed = [p for p in prows if p.seed in (None, c.TRAIN_SEEDS[0])]
    one = _independent_contrasts(first_seed, sorted({r["parent"] for r in rows}))
    assert abs(one[c.C1] - want[c.C1]) > 1e-3  # and so does averaging the seeds


def _varied_run(n_parents=24):
    """Synthetic rows with per-parent shares and policy rows chosen from them (fixtures; no
    result): R*age takes fork 1, each full-ranker seed a fork of its own."""
    rows, _ = _synthetic_run(n_parents)
    rng = np.random.default_rng(7)
    prows = []
    for r in rows:
        for runs in r["outcomes"].values():
            runs[0]["share"] = runs[0]["equal_share"] = float(np.round(rng.random(), 3))
        if r["parent"] % 3 == 0:  # R*age's fork is the best one: no opportunity over it
            r["outcomes"]["1"][0]["share"] = r["outcomes"]["1"][0]["equal_share"] = 1.0
        for name in (*c.RULE_POLICIES, c.REFERENCE_POLICY):
            prows.append(c._policy_row(r, name, None, None, 1))
        for t in c.TREATMENTS:
            for seed in c.TRAIN_SEEDS:
                prows.append(c._policy_row(r, f"ranker_{t}", t, seed, int(rng.integers(4))))
    return rows, prows


def _independent_decomposition(rows, prows):
    """H and U per parent recomputed from the stored rows alone: M the largest salt-zero share
    over the menu, R the share of R*age's stored choice, L the mean over the seeds of the share
    of each full-ranker choice, cells weighted .225/.025/.125."""
    w = {}
    for cell in c.CELLS:
        fresh = cell.startswith("age2")
        accurate = ("adv_busy" in cell) == ("act_busy" in cell)
        w[cell] = (0.225 if accurate else 0.025) if fresh else 0.125
    share = {}
    for r in rows:
        for k, runs in r["outcomes"].items():
            share[(r["parent"], r["cell"], int(k))] = next(
                x["share"] for x in runs if x["salt"] == 0
            )
    choice = {}
    for p in prows:
        if p.policy in ("rstar_age", "ranker_full"):
            choice.setdefault((p.policy, p.parent, p.cell), []).append(p.choice)
    h, u = {}, {}
    for r in rows:
        key = (r["parent"], r["cell"])
        m = max(share[(*key, i)] for i in range(len(r["focal"]["menu"])))
        rr = share[(*key, choice[("rstar_age", *key)][0])]
        ll = np.mean([share[(*key, k)] for k in choice[("ranker_full", *key)]])
        h[r["parent"]] = h.get(r["parent"], 0.0) + w[r["cell"]] * 100 * (m - rr)
        u[r["parent"]] = u.get(r["parent"], 0.0) + w[r["cell"]] * 100 * (m - ll)
    return h, u


def test_the_decomposition_of_contrast_1_is_recomputed_from_the_rows():
    """H = 100 (M - R) and U = 100 (M - L), weighted within parent and averaged over whole
    parents, recomputed independently from the rows; H - U reproduces the unrounded contrast 1
    and the fraction of parent-level H of at least five points is the one counted here. The
    analysis labels it descriptive and the reports show it beside the verdict."""
    rows, prows = _varied_run()
    a = _synthetic_analysis("eval", _f_corpus(), prows, rows=rows)
    d = a["decomposition"]
    h, u = _independent_decomposition(rows, prows)
    assert not d["withheld"] and d["reasons"] == []
    assert d["covered_parents"] == d["registered_parents"] == len(h) == 24
    assert d["h_points"] == pytest.approx(np.mean(list(h.values())), abs=1e-9)
    assert d["u_points"] == pytest.approx(np.mean(list(u.values())), abs=1e-9)
    c1 = a["contrasts"][c.C1]["estimate"]
    assert abs(d["h_points"] - d["u_points"] - c1) <= c.IDENTITY_TOLERANCE
    assert d["identity_abs_error"] <= c.IDENTITY_TOLERANCE
    at_five = sum(v >= 5 for v in h.values())
    assert 0 < at_five < len(h)  # the fixture has parents on both sides of five points
    assert d["h_at_least_five_parents"] == at_five
    assert d["h_at_least_five"] == pytest.approx(at_five / len(h))
    assert "descriptive" in d["label"] and "realised outcomes (hindsight)" in d["label"]
    assert "after the fact" not in d["label"]
    assert "salt zero" in d["label"] and "no bound on any population" in d["label"]
    assert "no change to any verdict" in d["label"]
    text = c.decomposition_text(d)
    assert f"H = {d['h_points']:.2f} points and U = {d['u_points']:.2f} points" in text
    # Counts are written as the rest of the page writes them.
    big = dict(d, covered_parents=1024, registered_parents=1024, h_at_least_five_parents=1000)
    big_text = c.decomposition_text(big)
    assert "1,024 of 1,024 registered parents" in big_text and "1,000 of 1,024" in big_text
    assert "small H" in text and "large H with a large U" in text
    assert "no inference that it was locally predictable" in text
    md = c.render(a)
    assert text in md and md.index(text) > md.index("Contrast 1:")


def test_the_decomposition_reading_is_withheld_when_incomplete_or_a_fork_is_invalid(tmp_path):
    """An invalid fork (here a hard violation in a fork no policy chose, which voids no
    contrast), a parent without its full-ranker rows, a stored choice that does not match its
    outcome or a void contrast 1 withholds H, U and the fraction; the coverage and the reasons
    are disclosed, in the analysis and in the program report beside the verdict."""
    from oal.program import report as rp

    rows, prows = _varied_run(12)
    violating = json.loads(json.dumps(rows))
    r0 = violating[0]
    chosen = {p.choice for p in prows if (p.parent, p.cell) == (r0["parent"], r0["cell"])}
    spare = next(i for i in range(4) if i not in chosen)
    r0["outcomes"][str(spare)][0]["hard_violations"] = 1
    missing = [p for p in prows if not (p.policy == "ranker_full" and p.parent == 300001)]
    altered = [
        c.replace(p, share=p.share + 0.01)
        if p.policy == "rstar_age" and (p.parent, p.cell) == (300002, c.CELLS[3])
        else p
        for p in prows
    ]
    void = [
        c.replace(p, hard_violations=1) if p.policy == "rstar_age" and p.parent == 300003 else p
        for p in prows
    ]
    cases = {
        "invalid fork": (violating, prows, "1 invalid forks", 11),
        "incomplete": (rows, missing, "covers 11 of 12 registered parents", 11),
        "mismatch": (rows, altered, "1 stored choices do not match", 11),
        "void": (rows, void, "contrast 1 is void", 12),
    }
    for name, (rws, prs, why, covered) in cases.items():
        a = _synthetic_analysis("eval", _f_corpus(), prs, rows=rws)
        d = a["decomposition"]
        if name == "invalid fork":
            assert not a["exclusion_rule"]["void"][c.C1]
        assert d["withheld"], name
        assert any(why in w for w in d["reasons"]), (name, d["reasons"])
        assert d["covered_parents"] == covered, name
        assert d["h_points"] is d["u_points"] is d["h_at_least_five"] is None, name
        text = c.decomposition_text(d)
        assert "Reading withheld" in text and f"coverage {covered} of 12" in text, name
        assert "points and U =" not in text and "reaches five points" not in text, name
        run = tmp_path / name.replace(" ", "_") / "eval"
        run.mkdir(parents=True)
        (run / "eval_rows.jsonl").write_text("{}\n")
        doc = json.loads(json.dumps(a, default=c._json_default))
        doc["eval_rows_sha256"] = rp.sha256_file(run / "eval_rows.jsonl")
        (run / "analysis.json").write_text(json.dumps(doc))
        # Beside the verdict: the reading of Table C2 (moved out of its caption), then this.
        # Under its own heading after the verdict; the reading of Table C2 stays below it.
        notes = rp.CStudy("").notes(run)
        assert len(notes) == 1 and rp.note_text(notes[0]) == text, name
        assert notes[0].heading == "Decomposition of contrast 1", name
        assert rp.CStudy("").tables(run)[1].notes == (rp.c_contrast_reading(doc),), name


def test_a_void_or_incomplete_contrast_gets_no_endpoint_sentence_or_containment_flag():
    """Ruling D: a contrast voided by an invalid simulation (a hard violation in R*age as much
    as in the ranker) or computed on fewer than the registered parents gets no endpoint
    sentence, no containment flag and no exclusion, in analysis.json, report.md and the program
    report alike; it gives its reasons and n."""
    _rows, prows = _synthetic_run()
    clean = _synthetic_analysis("eval", _f_corpus(), prows)
    assert clean["exclusion_rule"]["c1_reading"].startswith("upper endpoint")
    assert clean["exclusion_rule"]["void"] == NO_VOID
    rule_bad = [
        c.replace(p, hard_violations=1)
        if p.policy == "rstar_age" and p.parent == 300003 and p.cell == c.CELLS[0]
        else p
        for p in prows
    ]
    missing = [p for p in prows if not (p.policy == "ranker_full" and p.parent == 300001)]
    for name, pr, why in (
        ("rule hard violation", rule_bad, "1 hard violations in rstar_age"),
        ("incomplete", missing, "computed on 11 of 12 registered parents"),
    ):
        a = _synthetic_analysis("eval", _f_corpus(), pr)
        ex = a["exclusion_rule"]
        assert ex["void"][c.C1], name
        assert why in ex["void_reasons"][c.C1], name
        assert _unavailable(ex["reading"], why), name
        assert ex["c1_upper_strictly_below_five"] is None, name
        assert ex["within_two_points"][c.C1] is None, name
        line = next(ln for ln in c.render(a).splitlines() if ln.startswith("Contrast 1:"))
        for text in (ex["c1_reading"], line):
            assert "upper endpoint" not in text and "strictly below" not in text, name
            assert "lies within [-2, +2]" not in text, name
        assert ex["c1_reading"].startswith("void (") and why in ex["c1_reading"], name
        assert a["contrasts"][c.C1]["void"] and why in a["contrasts"][c.C1]["void_reasons"]
        row = next(ln for ln in c.render(a).splitlines() if ln.startswith(f"| {c.C1} "))
        cols = [x.strip() for x in row.strip("|").split("|")]
        assert cols[5] == "-" and cols[6].startswith("yes: ") and why in cols[6], (name, cols)
    # R*age's violation voids every contrast that reads R*age, and only those.
    void = _synthetic_analysis("eval", _f_corpus(), rule_bad)["exclusion_rule"]["void"]
    assert void == NO_VOID | {
        c.C1: True,
        "c4_full_minus_rule_stale_misleading": True,
        "c5_advantage_stale_misleading_minus_fresh_accurate": True,
    }
    inc = _synthetic_analysis("eval", _f_corpus(), missing)
    assert inc["contrasts"][c.C1]["n"] == 11 and "n = 11" in inc["exclusion_rule"]["c1_reading"]
    assert all(inc["exclusion_rule"]["void"].values())
    # On every parent, but one ranker_no_fresh seed missing or duplicated in one cell: contrast
    # 2 averages the wrong seeds there and is void; contrasts that do not read it are not.
    i = next(i for i, p in enumerate(prows) if p.policy == "ranker_no_fresh" and p.seed == 2103)
    for pr in ([p for j, p in enumerate(prows) if j != i], [*prows, prows[i]]):
        a = _synthetic_analysis("eval", _f_corpus(), pr)
        ex = a["exclusion_rule"]
        assert ex["void"] == NO_VOID | {"c2_full_minus_no_fresh_weighted": True}
        assert ex["void_reasons"]["c2_full_minus_no_fresh_weighted"] == [
            "1 policy-parent-cells without exactly one row per applicable training seed"
        ]
        assert a["contrasts"]["c2_full_minus_no_fresh_weighted"]["n"] == 12
        assert ex["within_two_points"]["c2_full_minus_no_fresh_weighted"] is None
        assert not ex["requirements"]["exact_coverage"]
        assert _unavailable(ex["reading"], "exact_coverage")


def test_the_program_report_gives_no_endpoint_for_a_void_or_incomplete_contrast(tmp_path):
    """The program report's C caption and contrast table (report.CStudy) follow ruling D too:
    an endpoint sentence only for a valid contrast 1 on the registered parents, a void column
    with the reasons, and n of the registered parents. An analysis written before the void
    reasons existed is checked again on its n."""
    from oal.program import report as rp

    _rows, prows = _synthetic_run()
    rule_bad = [
        c.replace(p, hard_violations=1) if p.policy == "rstar_age" and p.parent == 300003 else p
        for p in prows
    ]
    missing = [p for p in prows if not (p.policy == "ranker_full" and p.parent == 300001)]
    cases = {
        "clean": _synthetic_analysis("eval", _f_corpus(), prows),
        "void": _synthetic_analysis("eval", _f_corpus(), rule_bad),
        "incomplete": _synthetic_analysis("eval", _f_corpus(), missing),
    }
    legacy = json.loads(json.dumps(cases["incomplete"], default=c._json_default))
    legacy["exclusion_rule"]["void"] = NO_VOID
    legacy["exclusion_rule"].pop("void_reasons")
    legacy["exclusion_rule"]["c1_reading"] = "upper endpoint -0.47 points is strictly below +5"
    for v in legacy["contrasts"].values():
        v.pop("void"), v.pop("void_reasons")
    cases["legacy"] = legacy
    for name, a in cases.items():
        d = tmp_path / name / "eval"
        d.mkdir(parents=True)
        (d / "eval_rows.jsonl").write_text("{}\n")
        a = json.loads(json.dumps(a, default=c._json_default))
        a["eval_rows_sha256"] = rp.sha256_file(d / "eval_rows.jsonl")
        (d / "analysis.json").write_text(json.dumps(a))
        frag = rp.CStudy("").tables(d)[1]
        # Contrast 1's reading is written right below the table, in its notes.
        notes = " ".join(frag.notes)
        if name == "clean":
            assert "Contrast 1: upper endpoint" in notes and "yes:" not in frag.html
            assert "upper endpoint" not in frag.caption
            assert "12 of 12" in frag.html
            continue
        assert "upper endpoint" not in frag.caption and "strictly below" not in frag.caption
        assert "upper endpoint" not in notes and "strictly below" not in notes, name
        assert "[-2, +2]" not in frag.caption, name
        assert "Void and not read: contrasts 1" in frag.caption, name
        assert "Contrast 1: void (" in notes and "n = " in notes, name
        assert "yes: " in frag.html, name
        if name in ("incomplete", "legacy"):
            assert "11 of 12" in frag.html and "computed on 11 of 12" in notes, name


def test_an_invalid_comparison_reads_unavailable_everywhere_and_plain_rstar_is_apart(tmp_path):
    """A valid comparison reads excluded or not excluded; one with an unmet requirement (here
    an unverified learner lock, contrast 1 itself not void) reads "unavailable" with its
    reasons in the analysis, report.md and the program report's headline and caption, with no
    endpoint sentence or containment flag. Plain R* is reported separately from the 15 counted
    policies in the program report's policy table."""
    from oal.program import report as rp

    _rows, prows = _synthetic_run()
    a = _synthetic_analysis("eval", _f_corpus(), prows, lock_verified=False)
    ex = a["exclusion_rule"]
    assert not ex["void"][c.C1]
    assert _unavailable(ex["reading"], "requirements not met: learner_lock_verified")
    assert ex["c1_reading"].startswith("unavailable (") and "upper endpoint" not in ex["c1_reading"]
    assert ex["c1_upper_strictly_below_five"] is None and ex["within_two_points"][c.C1] is None
    md = c.render(a)
    line = next(ln for ln in md.splitlines() if ln.startswith("Contrast 1:"))
    assert "unavailable (requirements not met" in line and "strictly below" not in line
    ok = _synthetic_analysis("eval", _f_corpus(), prows)
    assert ok["exclusion_rule"]["reading"] in c.VERDICTS
    for name, doc in (("unavailable", a), ("valid", ok)):
        run = tmp_path / name / "eval"
        run.mkdir(parents=True)
        (run / "eval_rows.jsonl").write_text("{}\n")
        doc = json.loads(json.dumps(doc, default=c._json_default))
        doc["eval_rows_sha256"] = rp.sha256_file(run / "eval_rows.jsonl")
        (run / "analysis.json").write_text(json.dumps(doc))
        study = rp.CStudy("")
        head = study.headline(run)
        tables = study.tables(run)
        policies, contrasts = tables[0], tables[1]
        assert c.REFERENCE_POLICY not in policies.html, name
        assert "Plain R*, reported separately outside the 15 counted policies" in policies.caption
        if name == "unavailable":
            assert head.startswith("Full ranker minus R*age: unavailable (requirements not met")
            assert "[" not in head and "upper end" not in head
            notes = " ".join(contrasts.notes)
            assert "Contrast 1: unavailable (" in notes
            assert "strictly below" not in contrasts.caption and "strictly below" not in notes
        else:
            assert "excluded only if the upper end is below +5" in head
            assert "Contrast 1: upper endpoint" in " ".join(contrasts.notes)
    wording = rp.DECISIONS["c"][0][1]
    assert "invalid or incomplete comparison is unavailable" in wording
    assert "Plain R* is reported separately" in wording


def _write_c_run(run: Path, a: dict) -> dict:
    from oal.program import report as rp

    run.mkdir(parents=True)
    (run / "eval_rows.jsonl").write_text("{}\n")
    doc = json.loads(json.dumps(a, default=c._json_default))
    doc["eval_rows_sha256"] = rp.sha256_file(run / "eval_rows.jsonl")
    (run / "analysis.json").write_text(json.dumps(doc))
    return doc


def test_an_unmet_requirement_leaves_contrast_1_unread_on_every_surface(tmp_path):
    """Ruling D: with a requirement unmet (here an unverified learner lock) and contrast 1 not
    void, the comparison is unavailable everywhere. The decomposition is withheld with that
    reason, also when a record written before carries a reading. Table C2 labels contrast 1's
    row unavailable and its caption says it is not read. The side-of-zero sentence leaves
    contrast 1 out of the valid contrasts. The decision line gives no endpoint."""
    from oal.program import report as rp

    rows, prows = _varied_run(12)
    a = _synthetic_analysis("eval", _f_corpus(), prows, rows=rows, lock_verified=False)
    ex = a["exclusion_rule"]
    assert not ex["void"][c.C1] and ex["unmet"] == ["learner_lock_verified"]
    d = a["decomposition"]
    assert d["withheld"] and d["h_points"] is None and d["h_minus_u_points"] is None
    assert any("requirements not met: learner_lock_verified" in w for w in d["reasons"])
    text = c.decomposition_text(d)
    assert "Reading withheld" in text and "reproduces the unrounded contrast 1" not in text
    # report.md: contrast 1's row is labelled unavailable, like a void row with its reasons.
    md = c.render(a)
    row = next(ln for ln in md.splitlines() if ln.startswith(f"| {c.C1} |"))
    assert "unavailable: requirements not met: learner_lock_verified" in row
    assert "reproduces the unrounded contrast 1" not in md
    # The program report: Table C2, its reading, the decision line and the decomposition.
    doc = _write_c_run(tmp_path / "unmet" / "eval", a)
    run = tmp_path / "unmet" / "eval"
    study = rp.CStudy("")
    c2 = study.tables(run)[1]
    first = re.search(r"<tr><td[^>]*>1\. full ranker − R\*age</td>.*?</tr>", c2.html).group(0)
    assert "unavailable: requirements not met: learner_lock_verified" in first
    assert "Unavailable and not read: contrast 1" in c2.caption
    reading = rp.c_contrast_reading(doc)
    assert "of 4 valid contrasts" in reading and "contrasts 1," not in reading
    assert not re.search(r"contrasts? 1\b(?!:)", reading.split("Contrast 1:")[0])
    line = rp.c_decision_line(doc)
    assert line.startswith("Full ranker minus R*age is unavailable (requirements not met")
    assert "[" not in line and "below +5" not in line
    notes = [rp.note_text(n) for n in study.notes(run)]
    assert "Reading withheld" in notes[-1] and "points and U =" not in notes[-1]
    # A record written before the decomposition took the exclusion's reasons still withholds.
    old = dict(doc)
    old["decomposition"] = _synthetic_analysis("eval", _f_corpus(), prows, rows=rows)[
        "decomposition"
    ]
    assert not old["decomposition"]["withheld"]
    (run / "analysis.json").write_text(json.dumps(old, default=c._json_default))
    notes = [rp.note_text(n) for n in study.notes(run)]
    assert "Reading withheld" in notes[-1] and "learner_lock_verified" in notes[-1]
    assert "reproduces the unrounded contrast 1" not in notes[-1]


def test_the_decomposition_carries_its_label_terms_and_no_subgroup_reading(tmp_path):
    """The decomposition's numbers carry the section's evidence label on the page. Its text
    says it licenses no subgroup reading and defines salt zero and the common continuation in
    one clause each."""
    from oal.program import report as rp

    rows, prows = _varied_run(12)
    a = _synthetic_analysis("eval", _f_corpus(), prows, rows=rows)
    text = c.decomposition_text(a["decomposition"])
    assert "no subgroup reading" in text and "no subgroup reading" in a["decomposition"]["label"]
    assert "Salt zero is the parent's own future disturbances" in text
    assert "under the common continuation every focal choice is followed by the same" in text
    run = tmp_path / "eval"
    doc = _write_c_run(run, a)
    ev = rp.CStudy._evidence(doc)  # this 12-parent fixture is a pilot
    assert ev == "pilot"
    notes = rp.CStudy("").notes(run)
    assert notes and all(getattr(n, "evidence", "") == ev for n in notes)
    sec = rp.Section(
        "c", "T", "", rp.Status("complete", {}, "r"), "eval", None, [], [], [], "", notes=notes
    )
    page = rp.render_section(sec, 1)
    assert (
        f"<h3>Decomposition of contrast 1</h3><p class=notes><span class='ev ev-{ev}'>{ev}</span>"
        in page
    )


def test_c_holds_back_its_f_derived_files_owner_only(tmp_path):
    """Fitted on F's corpus, C's raw analysis, learner lock, check 8 detail, blocked selection
    tables and model weights are owner-only, as F's held-back files are; C's private
    development demonstrations carry no F detail and are left as written."""
    for name in c.HELD_BACK_FILES:
        p = tmp_path / name
        if name == "models":
            p.mkdir()
            (p / "ranker_full_s2101.pt").write_text("w")
        else:
            p.write_text("{}")
        os.chmod(p, 0o755 if p.is_dir() else 0o644)
    (tmp_path / "report.md").write_text("# C")
    os.chmod(tmp_path / "report.md", 0o644)
    assert c.hold_back(tmp_path, from_f=False) == []
    assert (tmp_path / "analysis.json").stat().st_mode & 0o777 == 0o644
    held = c.hold_back(tmp_path, from_f=True)
    assert {p.name for p in held} == set(c.HELD_BACK_FILES)
    for name in c.HELD_BACK_FILES:
        assert (tmp_path / name).stat().st_mode & 0o077 == 0, name
    assert (tmp_path / "models" / "ranker_full_s2101.pt").stat().st_mode & 0o077 == 0
    assert (tmp_path / "report.md").stat().st_mode & 0o777 == 0o644  # a release surface


def test_c_withholds_protected_f_detail_from_its_release_surfaces(tmp_path):
    """Ruling C: fitted on F's corpus, C's report.md and the program report name what is
    deferred and show none of it: no threshold summaries on F's development decisions, no
    calibration bins or bin counts, no number of forked candidates, no learner-lock
    memberships; the locked triples, Brier scores and calibration errors are released. A pilot
    on C's private demonstrations carries no F information and keeps its summaries."""
    from oal.program import report as rp

    _rows, prows = _synthetic_run()
    a = _synthetic_analysis("eval", _f_corpus(), prows)
    a["thresholds"]["full"] |= {"mean_share": 0.671717, "fallback_rate": 0.448811, "violations": 0}
    a["calibration"] = {
        "full": {
            "2101": {
                "ontime": {
                    "n": 26691,
                    "brier": 0.1281,
                    "ece": 0.0545,
                    "outcome_variance": 0.00631997,
                    "bins": [{"count": 64271, "mean_observed": 0.0993311}],
                },
                "trouble": {"n": 26691, "brier": 0.0412, "ece": 0.0101, "bins": []},
                "share_error": {"mean_abs": 0.1706, "bias": -0.0377, "rmse": 0.2253, "n": 26691},
            }
        }
    }
    assert c.withholds_f_detail(a["training_corpus"])
    md = c.render(a)
    run = tmp_path / "eval"
    run.mkdir()
    (run / "eval_rows.jsonl").write_text("{}\n")
    doc = json.loads(json.dumps(a, default=c._json_default))
    doc["eval_rows_sha256"] = rp.sha256_file(run / "eval_rows.jsonl")
    (run / "analysis.json").write_text(json.dumps(doc))
    frags = rp.CStudy("").tables(run)
    html = (
        md
        + " ".join(f.html + f.caption for f in frags)
        + " ".join(rp.note_text(n) for n in rp.CStudy("").notes(run))
    )
    for protected in ("0.6717", "0.4488", "26691", "64271", "0.0993", "0.00631", "validation mean"):
        assert protected not in html, protected
    assert "0.1281" in html and "0.0545" in html  # the required diagnostics stay
    assert "std_max=0.025" in md  # the locked triple is released
    # C's own report says what it defers; the program report names it under "Held back from
    # release" (rp.c_release_text), and the table captions keep to their columns.
    assert c.withheld_text() in md and not any("Deferred as" in f.caption for f in frags)
    release = rp.c_release_text(doc)
    for what, _why in c.WITHHELD_F_DETAIL:
        assert what in c.withheld_text() and what in release
    assert "c/eval/report.md" in release and c.RELEASED_C_DETAIL in release
    private = _synthetic_analysis("dev", None, prows)
    assert not c.withholds_f_detail(private["training_corpus"])
    assert "validation mean" in c.render(private) and c.withheld_text() not in c.render(private)


def test_an_invalid_ablation_voids_its_contrast():
    """amendments.md row C and ruling D: a failed forbidden-change check voids the contrast of
    that ablation (and an actual-load leak in the full record every contrast), besides failing
    its requirement."""
    rows, prows = _synthetic_run()
    leaks = {
        "no_fresh": (lambda age, adv, act: f"{age}{adv}", "c2_full_minus_no_fresh_weighted"),
        "no_msgs": (lambda age, adv, act: f"{age}{adv}", "c3_full_minus_no_msgs_weighted"),
        "full": (lambda age, adv, act: f"{age}{adv}{act}", None),
    }
    for view, (digest, contrast) in leaks.items():
        leaky = json.loads(json.dumps(rows))
        for r in leaky:
            r["focal"]["record_digest"][view] = digest(*c.parse_cell(r["cell"]))
        val = c.ablation_validity(leaky)
        key = {
            "no_fresh": "no_fresh_age_invariant",
            "no_msgs": "no_msgs_advert_invariant",
            "full": "record_blind_to_actual_load",
        }[view]
        assert val[key] is False and sum(v is False for v in val.values()) == 1, view
        a = _synthetic_analysis("eval", _f_corpus(), prows, rows=leaky)
        ex = a["exclusion_rule"]
        want = NO_VOID | ({contrast: True} if contrast else dict.fromkeys(NO_VOID, True))
        assert ex["void"] == want, view
        assert ex["unmet"] and _unavailable(ex["reading"], "requirements not met"), view
        for k, v in ex["void"].items():
            if v:
                assert ex["within_two_points"][k] is None
                assert any("invalid" in w or "actual load" in w for w in ex["void_reasons"][k])
    assert all(v is True for v in c.ablation_validity(rows).values())


def test_the_comparator_must_be_age_capable_and_reproduce_rstar_at_zero_penalty():
    _rows, prows = _synthetic_run()
    for over in ({"age_capable": False}, {"zero_penalty_reproduces_rstar": False}):
        a = _synthetic_analysis("eval", _f_corpus(), prows, age_over=over)
        assert a["exclusion_rule"]["unmet"] == ["age_capable_comparator"], over
        assert _unavailable(a["exclusion_rule"]["reading"], "age_capable_comparator")
        assert not a["validity"]["age_capable_comparator"]
    assert _synthetic_analysis("eval", _f_corpus(), prows)["exclusion_rule"]["unmet"] == []


def test_a_hard_violation_in_any_salt_marks_the_policy_row():
    r = _row(300000, c.CELLS[0], {}, [0.7, 0.8, 0.75, 0.6])
    r["outcomes"]["1"] = [
        {"salt": 0, "share": 0.8, "equal_share": 0.8, "focal_qualifying": 1.0},
        {
            "salt": 1,
            "share": 0.6,
            "equal_share": 0.6,
            "focal_qualifying": 1.0,
            "hard_violations": 2,
        },
    ]
    assert c._policy_row(r, "rstar_age", None, None, 1).hard_violations == 2
    assert c._policy_row(r, "rstar_age", None, None, 0).hard_violations == 0


def test_threshold_scores_are_equal_means_over_the_training_seeds(monkeypatch):
    """Ruling A: each triple's validation mean is the equal mean over the three training seeds of
    the decision means, violations are summed over seeds, the fallback rate averaged."""
    from types import SimpleNamespace

    share = np.asarray([[0.1, 0.9], [0.5, 0.3], [0.2, 0.4]], np.float32)
    viol = np.asarray([[False, True], [False, False], [True, False]])
    picks = {"a": np.asarray([0, 0, 0]), "b": np.asarray([1, 1, 1]), "c": np.asarray([1, 0, 1])}
    fb = {"a": np.asarray([True, False, False]), "b": np.zeros(3, bool), "c": np.ones(3, bool)}
    monkeypatch.setattr(
        c,
        "ranker_act_blocks",
        lambda ens, blocks, fallback, triple: {"choices": picks[ens], "fallback": fb[ens]},
    )

    class _Val(SimpleNamespace):
        def __len__(self):
            return 3

    val = _Val(
        views={"full": {}},
        fallback={"full": None},
        forked=np.ones((3, 2), bool),
        targets={"share": share},
        violation=viol,
    )
    table = c.threshold_table({2101: "a", 2102: "b", 2103: "c"}, val, "full")
    assert len(table) == 18
    row = table[0]
    means = [np.mean(share[np.arange(3), picks[s]]) for s in "abc"]
    assert row["mean_share"] == pytest.approx(np.mean(means))
    assert abs(row["mean_share"] - means[0]) > 1e-3
    assert row["violations"] == sum(int(viol[np.arange(3), picks[s]].sum()) for s in "abc") == 3
    assert row["fallback_rate"] == pytest.approx(np.mean([np.mean(fb[s]) for s in "abc"]))
    assert set(row["per_seed"]) == {"2101", "2102", "2103"}


def test_rejected_or_errored_cells_void_the_contrasts_they_enter_and_are_published():
    """A rejected parent-cell or an engine error in any candidate run is recorded with its
    reason, voids the contrasts that read that cell and is listed; the analysis, the report and
    the headroom are still produced."""
    rows, prows = _synthetic_run()
    # A fresh, inaccurate cell (read by contrasts 1-3 only) rejected on one parent, and an
    # engine error in a stale misleading cell (read by every contrast) on another.
    fresh_wrong = c.cell_label(2, True, False)
    stale = c.STALE_MISLEADING[0]
    rows = json.loads(json.dumps(rows))
    rows = [
        {"parent": r["parent"], "cell": r["cell"], "rejected": "no release at T"}
        if (r["parent"], r["cell"]) == (300002, fresh_wrong)
        else r
        for r in rows
    ]
    for r in rows:
        if (r["parent"], r["cell"]) == (300005, stale):
            r["outcomes"]["3"] = [{"salt": 0, "error": "engine panicked"}]
    bad = {(300002, fresh_wrong), (300005, stale)}
    pr = [p for p in prows if (p.parent, p.cell) not in bad]
    a = _synthetic_analysis("eval", _f_corpus(), pr, rows=rows)
    cells = {(b["parent"], b["cell"]): b["reason"] for b in a["evaluation_cell_problems"]}
    assert cells[(300002, fresh_wrong)] == "rejected: no release at T"
    assert "engine error in candidate 3" in cells[(300005, stale)]
    ex = a["exclusion_rule"]
    assert ex["void"] == dict.fromkeys(NO_VOID, True)
    assert not ex["requirements"]["exact_coverage"]
    assert _unavailable(ex["reading"], "contrast 1 is void", "exact_coverage")
    assert "2 rejected or errored evaluation parent-cells" in ex["void_reasons"][c.C1]
    assert (
        "1 rejected or errored evaluation parent-cells"
        in ex["void_reasons"]["c4_full_minus_rule_stale_misleading"]
    )
    assert a["contrast_parents"][c.C1] == 10
    assert a["contrast_parents"]["c4_full_minus_rule_stale_misleading"] == 11
    assert a["headroom"]["parents"] == 10
    text = c.render(a)
    assert "## Evaluation cells not scored (2" in text
    assert f"parent 300002 {fresh_wrong}: rejected: no release at T" in text
    # Only the rejected cell: contrasts 4 and 5 do not read it and stay on the registered set,
    # but exact coverage still fails.
    rows2 = [
        r
        if (r["parent"], r["cell"]) != (300005, stale)
        else next(x for x in _synthetic_run()[0] if (x["parent"], x["cell"]) == (300005, stale))
        for r in rows
    ]
    pr2 = [p for p in prows if (p.parent, p.cell) != (300002, fresh_wrong)]
    a2 = _synthetic_analysis("eval", _f_corpus(), pr2, rows=rows2)
    assert a2["exclusion_rule"]["void"] == NO_VOID | {
        c.C1: True,
        "c2_full_minus_no_fresh_weighted": True,
        "c3_full_minus_no_msgs_weighted": True,
    }
    assert a2["contrasts"]["c4_full_minus_rule_stale_misleading"]["n"] == 12
    assert not a2["exclusion_rule"]["requirements"]["exact_coverage"]
    # A parent the rows never mention at all is missing from the registered set.
    a3 = _synthetic_analysis(
        "eval", _f_corpus(), prows, registered_parents=[*range(300000, 300012), 300099]
    )
    assert a3["parents"] == 13 and all(a3["exclusion_rule"]["void"].values())
    assert "computed on 12 of 13 registered parents" in a3["exclusion_rule"]["void_reasons"][c.C1]


def test_headroom_is_labelled_descriptive_in_sample_and_bounds_no_contrast():
    a = _synthetic_analysis("eval", _f_corpus())
    text = c.render(a)
    assert "gaps bound" not in text and "bound what" not in text
    head = next(ln for ln in text.splitlines() if ln.startswith("## Headroom"))
    assert "descriptive" in head and "in-sample" in head and "not a bound on any contrast" in head
    assert a["headroom"]["label"] == c.HEADROOM_LABEL and "not a bound" in c.HEADROOM_LABEL
    assert "bound contrasts" not in (c.headroom.__doc__ or "")


def test_the_eval_guard_refuses_private_demonstrations(capsys):
    """A refusal exits 2 with its reason on stderr (never SystemExit(str), which exits 1)."""
    code = c.main(["run", "--split", "eval", "--out", "x", "--bin", "x", "--demo-parents", "64"])
    assert code == c.EXIT_REFUSED == 2
    msg = capsys.readouterr().err
    assert "protocol's demonstrations" not in msg
    assert "no private demonstration set" in msg and "ruling A" in msg
    with pytest.raises(c.Refused, match="ruling A"):
        c.demonstration_parents("eval", None)


def test_refusals_exit_2_and_blocking_checks_exit_3_never_1(monkeypatch, capsys, tmp_path):
    """The program's exit codes: 2 refused before doing anything, 3 a registered check failed
    or a gate blocks (never retried). An exit of 1 would read as an infrastructure failure the
    launcher retries."""
    from oal.program import c_lock

    args = ["run", "--split", "dev", "--out", str(tmp_path / "o"), "--bin", "x"]
    for exc, code, word in (
        (c.Refused("a stale pin"), 2, "refused"),
        (c_lock.LockRefused("a changed lock"), 2, "refused"),
        (c.Blocked("an empty eligible grid"), 3, "blocked"),
    ):

        def boom(_args, exc=exc):
            raise exc

        monkeypatch.setattr(c, "run", boom)
        assert c.main(args) == code, exc
        err = capsys.readouterr().err
        assert f"c_judgment {word}: {exc}" in err
    assert c.main(["contender", str(tmp_path)]) == 2
    assert "no learner_lock.json" in capsys.readouterr().err
    assert c.main([*args, "--f-corpus", "d", "--demo-parents", "3"]) == 2
    with pytest.raises(c.Refused, match="eval tiers"):
        c._split_parents("eval", 100)
    # Through the interpreter, as the launcher sees it.
    import subprocess
    import sys

    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "oal.program.c_judgment",
            "run",
            "--split",
            "eval",
            "--out",
            str(tmp_path / "e"),
            "--bin",
            "x",
            "--epochs",
            "3",
        ],
        capture_output=True,
        text=True,
        cwd=REPO / "python",
        check=False,
    )
    assert r.returncode == 2 and "c_judgment refused" in r.stderr, (r.returncode, r.stderr)


def test_a_run_that_cannot_resume_from_its_lock_says_which_directory_to_archive(tmp_path):
    """run_c.sh dev --f-corpus over an earlier pilot's lock: refused (exit 2), naming the run
    directory to archive and both runs' inputs."""
    out = tmp_path / "c" / "dev"
    lock = {"source": {"source": c.PRIVATE_SOURCE, "demo_parents": 60}}
    src = {"source": c.F_CORPUS_SOURCE, "profile": "development"}
    msg = c.resume_refusal(out, lock, src, ["the lock's source is not this run's"])
    assert str(out / "learner_lock.json") in msg and "refusing to resume" in msg
    assert f"Archive the run directory {out}" in msg
    assert "development pilot" in msg and "Experiment F corpus (development profile)" in msg


def _identity(**over):
    return {"sha256": "b" * 64, "rstar": "edf_pull", "family_digest": "f" * 64} | over


def test_frozen_rstar_age_records_family_and_binary_and_eval_refuses_a_stale_one(tmp_path):
    """judgment-2: rstar_age.json binds R*age to the family digest, the binary and R*; the
    held-out split refuses one refitted with another, or one that records neither."""
    rows, _ = _synthetic_run(2)
    comp = c.age_comparison(rows, "edf_pull")
    path = tmp_path / "rstar_age.json"
    d = c.freeze_age(comp, "rows", _identity(), path)
    assert d["family_digest"] == "f" * 64 and d["binary"]["sha256"] == "b" * 64
    assert d["rstar"] == "edf_pull"
    assert c.load_frozen_age(path, _identity(), "edf_pull")["rstar_age"] == comp["selected"]
    for ident, rstar, what in (
        (_identity(family_digest="0" * 64), "edf_pull", "family_digest"),
        (_identity(sha256="c" * 64), "edf_pull", "binary sha256"),
        (_identity(), "greedy_pull", "rstar"),
    ):
        with pytest.raises(c.Refused, match=what):
            c.load_frozen_age(path, ident, rstar)
    # A freeze from before this record (the committed file until the next dev run) is stale.
    old = {k: v for k, v in d.items() if k not in ("family_digest", "binary", "rstar")}
    path.write_text(__import__("json").dumps(old))
    with pytest.raises(c.Refused, match="stale"):
        c.load_frozen_age(path, _identity(), "edf_pull")
    assert c.load_frozen_age(path)["rstar_age"] == comp["selected"]  # development reads it


def test_the_run_manifest_records_the_learner_lock(tmp_path):
    """manifest.json names the learner lock (file hash and lock hash), the locked models,
    thresholds, selection tables and preprocessing, the binary and the frozen rules."""
    from oal.program import c_lock

    (tmp_path / "models").mkdir()
    models = {}
    for t in c.TREATMENTS:
        f = tmp_path / "models" / f"ranker_{t}_s2101.pt"
        f.write_bytes(t.encode())
        models[f"ranker_{t}_s2101"] = {
            "path": f"models/{f.name}",
            "sha256": c.file_sha256(f),
            "treatment": t,
            "seed": 2101,
        }
    lock = _lock(models)
    c_lock.write(tmp_path, lock)
    corpus = c.private_corpus(64, {"train": 40, "dev": 12})
    age = {"rstar_age": "edf_pull_age[b=0.5]", "family_digest": "f" * 64, "binary": {}}
    m = c.run_manifest("dev", "pilot", _identity(), age, corpus, tmp_path, lock)
    assert m["schema"] == c.MANIFEST_SCHEMA and m["study_status"] == "pilot"
    assert m["learner_lock"]["lock_sha256"] == lock["lock_sha256"]
    assert m["learner_lock"]["sha256"] == c.file_sha256(tmp_path / "learner_lock.json")
    for k, v in models.items():
        assert m["models"][k]["sha256"] == v["sha256"]
    assert m["thresholds_sha256"] == lock["thresholds_sha256"]
    assert m["binary"]["sha256"] == "b" * 64 and m["frozen_rstar"]["rstar"] == "edf_pull"


def _lock(models=None, **over):
    from oal.program import c_lock

    th = {t: {"std_max": 0.025, "margin_min": 0.0, "trouble_max": 0.1} for t in c.TREATMENTS}
    kw = {
        "profile": "dev",
        "source": {"source": c.PRIVATE_SOURCE, "demo_rows_sha256": "a" * 64},
        "training": {"train": {"decisions": 40}, "dev": {"decisions": 12}},
        "rules": {"rstar": "edf_pull", "rstar_age": "edf_pull_age[b=0.5]"},
        "build": {"oal_judgment_sha256": "b" * 64},
        "learner": {"seeds": [2101], "epochs": 60},
        "preprocessing": {"scheme": "fixture"},
        "models": models
        or {
            "ranker_full_s2101": {
                "path": "m.pt",
                "sha256": "c" * 64,
                "treatment": "full",
                "seed": 2101,
            }
        },
        "thresholds": th,
        "tables": {t: [] for t in c.TREATMENTS},
        "selection_rule": c.SELECTION_RULE,
        "check8": {"status": "pass"},
    }
    return c_lock.build(**(kw | over))


def test_a_frozen_rstar_other_than_the_constructions_is_refused(tmp_path, monkeypatch):
    """judgment-3: C reads R* without a default and refuses one its construction (continuations,
    manifest default, R*age base) does not run."""
    import json

    d = json.loads(c.FROZEN_RSTAR.read_text())
    assert c.load_frozen_rstar()["rstar"] == c.AGE_BASE == "edf_pull"
    d["rstar"] = "earliest_delivery"
    p = tmp_path / "rstar.json"
    p.write_text(json.dumps(d))
    monkeypatch.setattr(c, "FROZEN_RSTAR", p)
    with pytest.raises(c.Refused, match="earliest_delivery"):
        c.rule_specs()
    with pytest.raises(c.Refused, match="earliest_delivery"):
        c.load_frozen_rstar()


def _binary() -> Path | None:
    cands = [os.environ.get("OAL_JUDGMENT_BIN")]
    if os.environ.get("OAL_BIN"):  # check.sh: oal-judgment is built beside oal
        cands.append(str(Path(os.environ["OAL_BIN"]).parent / "oal-judgment"))
    if os.environ.get("CARGO_TARGET_DIR"):
        cands.append(str(Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "oal-judgment"))
    cands.append(str(REPO / "target" / "release" / "oal-judgment"))
    for x in cands:
        if x and Path(x).is_file() and os.access(x, os.X_OK):
            return Path(x)
    return None


@pytest.fixture(scope="module")
def native_rows(tmp_path_factory):
    b = _binary()
    if b is None:
        pytest.skip("oal-judgment is not built")
    out = tmp_path_factory.mktemp("c") / "rows.jsonl"
    rows, stats = c.run_rows(b, [(300000, "all"), (300001, "all")], [0], 2, out)
    demo, _ = c.run_rows(
        b, [(p, "all") for p in (300002, 300003)], c.DEMO_SALTS, 2, out.with_name("demo.jsonl")
    )
    return rows, demo, stats


def test_native_rows_pass_the_forbidden_change_checks(native_rows):
    rows, _, stats = native_rows
    assert stats["rejected"] == 0 and stats["rows"] == 16
    assert stats["rstar"] == "edf_pull"
    assert all(c.ablation_validity(rows).values())
    for r in rows:
        assert r["focal"]["trigger"] == "Release"
        assert {"run_local", "offer:D", "offer:F", "defer"} <= set(r["focal"]["menu"])


def test_invariance_holds_through_the_actual_learner_and_fallback(native_rows):
    from oal.ranker.model import RankerConfig, train_ranker

    rows, demo, _ = native_rows
    by = {(r["parent"], r["cell"]): i for i, r in enumerate(rows)}
    for t, pair in (
        ("no_fresh", lambda a, v, x: c.cell_label(90, v, x)),
        ("no_msgs", lambda a, v, x: c.cell_label(a, True, x)),
    ):
        ens, _ = train_ranker(c.demo_dataset(demo, t), RankerConfig(epochs=2, threads=1), 2101)
        pred = c.predictions(ens, rows, t)
        for triple in ((0.025, 0.0, 0.1), (0.1, 0.01, 1.0)):
            act = c.ranker_act(ens, rows, t, "edf_pull_age[b=2]", triple)
            for (p, cell), i in by.items():
                age, adv, actual = c.parse_cell(cell)
                j = by[(p, pair(age, adv, actual))]
                assert act["choices"][i] == act["choices"][j], (t, cell)
                assert act["fallback"][i] == act["fallback"][j]
                for k in pred:
                    assert np.array_equal(pred[k][i], pred[k][j])


def test_k_effective_counts_distinct_continuations(native_rows):
    _, demo, _ = native_rows
    k = c.k_effective(demo)
    assert k["decisions"] == 16
    assert 0 <= k["with_distinct_continuations"] <= 16


def test_headroom_orders_the_information_levels(native_rows):
    rows, _, _ = native_rows
    h = c.headroom(rows)
    assert h["parents"] == 2
    eps = 1e-12
    assert h["oracle"] + eps >= h["information_optimal"] >= h["age_blind"] - eps
    assert h["age_blind"] + eps >= h["message_blind"]


def test_the_binary_reports_its_identity_and_refuses_another_rstar(tmp_path, native_rows):
    """judgment-3 (native): `oal-judgment` takes the frozen R* as --rstar and refuses any rule
    it does not run, before writing a row; `identity` gives the family digest recorded in
    rstar_age.json (judgment-2)."""
    import subprocess

    _, _, stats = native_rows
    b = _binary()
    ident = c.binary_identity(b, "edf_pull")
    assert ident["rstar"] == ident["rstar_age_base"] == "edf_pull"
    assert ident["family_digest"] == stats["family_digest"]
    assert ident["sha256"] == c.file_sha256(b)
    with pytest.raises(c.Refused, match="earliest_delivery"):
        c.binary_identity(b, "earliest_delivery")
    out = tmp_path / "never.jsonl"
    with pytest.raises(subprocess.CalledProcessError):
        c.run_rows(b, [(300000, "all")], [0], 1, out, rstar="earliest_delivery")
    assert not out.exists()


# ----- the corpus C trains on, the program freeze record, development seeds --------------------


def test_a_development_run_draws_its_demonstrations_from_the_integration_namespace():
    """Development never generates a parent of F's production stream (its test and hardware
    holdout included): the private demonstrations come from the integration namespace."""
    from oal.env import demo_seeds

    ps, source = c.demonstration_parents("dev", None)
    assert ps == list(range(1000, 2000)) and "integration" in source
    assert c.demonstration_parents("dev", 64)[0] == list(range(1000, 1064))
    with pytest.raises(c.Refused, match="integration"):
        c.demonstration_parents("dev", 1001)
    stream = {int(x) for x in demo_seeds(range(4096))}
    assert not stream & set(ps)


def _f_freeze(**over) -> dict:
    doc = {
        "schema": c.F_FREEZE_SCHEMA,
        "profile": "production",
        "tier": "full",
        "status": "frozen",
        "reasons": [],
        "strata": {"judgment": {"available": True}},
        "sealed": {"commitment": "ab" * 32},
        "checks": {"leakage": {str(i): {"status": "pass"} for i in range(1, 11)}},
        "git": {"revision": "c" * 40, "clean": True},
    }
    for k, v in over.items():
        doc[k] = v
    return doc


@pytest.mark.parametrize(
    ("over", "why"),
    [
        ({"profile": "development"}, "development corpus"),
        ({"tier": "half"}, "not full"),
        ({"status": "development"}, "not frozen"),
        ({"status": "not_frozen", "reasons": ["a leakage check failed"]}, "leakage"),
        ({"strata": {"judgment": {"available": False}}}, "no judgment stratum"),
        ({"sealed": {}}, "not sealed"),
        ({"git": {"clean": False}}, "dirty"),
        ({"schema": "oal.f.freeze/1"}, "schema"),
        ({"schema": "oal.f.freeze/2"}, "schema"),
        ({"checks": {"leakage": {str(i): {"status": "pass"} for i in range(1, 10)}}}, "ten"),
        (
            {
                "checks": {
                    "leakage": {
                        str(i): {"status": "pass" if i != 8 else "fail"} for i in range(1, 11)
                    }
                }
            },
            "check 8",
        ),
    ],
)
def test_the_held_out_run_needs_fs_sealed_production_corpus(over, why):
    assert c.f_corpus_problems(_f_freeze()) == []
    probs = c.f_corpus_problems(_f_freeze(**over))
    assert probs and any(why in p for p in probs), probs
    assert c.f_corpus_problems(None)


def test_the_program_freeze_record_must_hold_this_oal_judgment():
    ident = {"sha256": "a" * 64}
    rec = {"mode": "eval", "frozen": True, "binaries_sha256": {"oal-judgment": "a" * 64}}
    assert c.program_freeze_problems(rec, ident, "eval") == []
    assert c.program_freeze_problems(None, ident, "dev")
    other = {**rec, "binaries_sha256": {"oal-judgment": "b" * 64}}
    assert "not this binary" in c.program_freeze_problems(other, ident, "eval")[0]
    dev = {**rec, "mode": "dev", "frozen": False}
    assert c.program_freeze_problems(dev, ident, "dev") == []
    assert "evaluation freeze" in c.program_freeze_problems(dev, ident, "eval")[0]


def _refused(capsys, argv, match):
    """``c.main(argv)`` refuses: exit 2 with ``match`` in its stderr."""
    import re

    code = c.main(argv)
    err = capsys.readouterr().err
    assert code == c.EXIT_REFUSED, (code, err)
    assert re.search(match, err), err


def test_the_held_out_run_refuses_to_start_without_a_sealed_f_corpus(tmp_path, capsys):
    """C refuses by itself, before it builds or scores anything: the program freeze record holds
    this binary, but F's corpus is missing, or development, or unsealed."""
    from oal.program import freeze as fz

    b = _binary()
    if b is None:
        pytest.skip("oal-judgment is not built")
    rec = {"mode": "eval", "frozen": True, "binaries_sha256": {"oal-judgment": fz.binary_sha256(b)}}
    (tmp_path / "freeze.json").write_text(json.dumps(rec))
    base = ["run", "--split", "eval", "--scored", "--bin", str(b), "--threads", "1"]
    base += ["--freeze", str(tmp_path / "freeze.json"), "--out", str(tmp_path / "out")]
    _refused(capsys, base, "sealed production corpus: no Experiment F")
    f = tmp_path / "f"
    f.mkdir()
    (f / "freeze.json").write_text(
        json.dumps(_f_freeze(profile="development", status="development"))
    )
    _refused(capsys, [*base, "--f-corpus", str(f)], "development corpus")
    (f / "freeze.json").write_text(json.dumps(_f_freeze(sealed={})))
    _refused(capsys, [*base, "--f-corpus", str(f)], "not sealed")
    # Another build's record is refused first.
    rec["binaries_sha256"]["oal-judgment"] = "0" * 64
    (tmp_path / "freeze.json").write_text(json.dumps(rec))
    _refused(capsys, [*base, "--f-corpus", str(f)], "not this binary")
    assert not (tmp_path / "out" / "eval_rows.jsonl").exists()


def test_c_never_trains_or_validates_on_a_parent_f_seals():
    """Program review F1: no parent Experiment F assigns to its test split or its hardware
    holdout trains a C ranker or chooses a threshold. C's partition is F's own assignment
    (f_corpus.assign, a held-out family taking the whole parent), not split_of alone. Pure
    hashing: no parent is generated."""
    from oal.program import f_corpus as F

    cfg = F.load_config()
    with pytest.raises(c.Refused, match="ruling A"):
        c.demonstration_partition("eval", None)
    for split in ("dev",):
        cands, _ = c.demonstration_parents(split, None)
        parts, source = c.demonstration_partition(split, None)
        assert "F's assignment" in source
        assert sorted(parts["train"] + parts["dev"] + parts[c.SEALED]) == sorted(cands)
        kinds = {s: Counter() for s in parts}
        for s, ps in parts.items():
            for p in ps:
                a = F.assign(cfg, str(p))
                kinds[s][a.split] += 1
                if s != c.SEALED:
                    assert a.kind == "ordinary" and a.split == s, (split, p, a)
        assert set(kinds["train"]) == {"train"} and set(kinds["dev"]) == {"dev"}
        # Not vacuous: F seals both test and hardware-holdout parents among the candidates, and
        # split_of alone would have put holdout parents into C's training and validation.
        assert kinds[c.SEALED]["test"] > 0 and kinds[c.SEALED]["holdout-hardware"] > 0
        leaked = [p for p in parts[c.SEALED] if c.split_of(p) in ("train", "dev")]
        assert leaked, split


def test_the_run_generates_only_fs_train_and_dev_parents(tmp_path, monkeypatch):
    """The run itself hands oal-judgment only F-train and F-dev demonstration parents: the
    demonstration stage is intercepted before anything is generated."""
    from oal.program import f_corpus as F

    seen = {}

    class Stop(Exception):
        pass

    def fake_rows(binary, items, salts, threads, out, rules=None, rstar=None, **kw):
        if all(cell == "all" for _, cell in items):  # the R*age stage
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("")
            return [], {}
        seen["parents"] = [p for p, _ in items]
        raise Stop

    monkeypatch.setattr(c, "binary_identity", lambda b, r: {"sha256": "a" * 64})
    monkeypatch.setattr(c, "run_rows", fake_rows)
    monkeypatch.setattr(c, "age_comparison", lambda rows, r: {})
    monkeypatch.setattr(c, "freeze_age", lambda *a, **k: {"rstar_age": c.age_spec(500)})
    args = c.argparse.Namespace(
        out=str(tmp_path / "out"),
        threads=1,
        bin="oal-judgment",
        split="dev",
        scored=False,
        parents=8,
        freeze=None,
        f_corpus=None,
        demo_parents=200,
        frozen_age=str(tmp_path / "age.json"),
        train_seeds="2101",
        epochs=1,
    )
    with pytest.raises(Stop):
        c.run(args)
    cfg = F.load_config()
    got = seen["parents"]
    assert got and len(got) < 200
    for p in got:
        a = F.assign(cfg, str(p))
        assert a.kind == "ordinary" and a.split in ("train", "dev"), (p, a)


# ----- resuming a run ---------------------------------------------------------------------------


def _fake_judgment(path: Path, log: Path) -> Path:
    """A stand-in `oal-judgment rows`: writes one row per item and the stats, and logs the call."""
    path.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >>"{log}"\n'
        "while [[ $# -gt 0 ]]; do case $1 in --out) out=$2; shift 2 ;; --rstar) r=$2; shift 2 ;;"
        " --items) items=$2; shift 2 ;; *) shift ;; esac; done\n"
        'while read -r p c; do echo "{\\"parent\\": $p, \\"cell\\": \\"$c\\"}"; done <"$items" >"$out"\n'
        'echo "{\\"rstar\\": \\"$r\\", \\"rows\\": 1}" >"$out.stats.json"\n'
    )
    path.chmod(0o755)
    return path


def test_a_rerun_reads_back_the_rows_it_already_generated(tmp_path):
    """C resumes like every runner: rows this binary already wrote for the same items, salts,
    rules and R* are read back, not generated again; any change, or an output an interrupted
    stage left without its key, runs the binary afresh."""
    log = tmp_path / "calls"
    b = _fake_judgment(tmp_path / "oal-judgment", log)
    out = tmp_path / "run" / "demo_rows.jsonl"
    items = [(1000, "all"), (1001, "all")]

    def calls() -> int:
        return len(log.read_text().splitlines()) if log.is_file() else 0

    rows, st = c.run_rows(b, items, c.DEMO_SALTS, 2, out, ["local_only"], rstar="edf_pull")
    assert calls() == 1 and st["resumed"] is False and len(rows) == 2
    again, st = c.run_rows(b, items, c.DEMO_SALTS, 8, out, ["local_only"], rstar="edf_pull")
    assert calls() == 1 and st["resumed"] is True and again == rows
    c.run_rows(b, items, [0], 2, out, ["local_only"], rstar="edf_pull")
    assert calls() == 2
    c.run_rows(b, items[:1], [0], 2, out, ["local_only"], rstar="edf_pull")
    assert calls() == 3
    Path(str(out) + ".key").unlink()  # an interrupted stage: output without its key
    c.run_rows(b, items[:1], [0], 2, out, ["local_only"], rstar="edf_pull")
    assert calls() == 4
    b.write_text(b.read_text() + "# another build\n")
    c.run_rows(b, items[:1], [0], 2, out, ["local_only"], rstar="edf_pull")
    assert calls() == 5


def test_a_resumed_stage_keeps_the_invocation_and_cost_its_own_run_measured(tmp_path):
    """Each stage records the invocation that measured it. Rows read back on resume carry
    the invocation and process time of the run that generated them (none recorded reads as
    None, never as a measured zero), and a model loaded on resume keeps its trainer's."""
    from oal.ranker.model import RankerConfig

    b = _fake_judgment(tmp_path / "oal-judgment", tmp_path / "calls")
    out = tmp_path / "run" / "demo_rows.jsonl"
    items = [(1000, "all")]
    _, st = c.run_rows(b, items, [0], 2, out, ["local_only"], rstar="edf_pull", invocation="A")
    assert st["invocation"] == "A" and st["resumed"] is False
    first_wall = st["process_wall_s"]
    _, st = c.run_rows(b, items, [0], 2, out, ["local_only"], rstar="edf_pull", invocation="B")
    assert st["resumed"] is True and st["invocation"] == "A"
    assert st["process_wall_s"] == first_wall
    key = Path(str(out) + ".key")
    key.write_text(key.read_text().split("\n")[0] + "\n")  # a key written before invocations
    _, st = c.run_rows(b, items, [0], 2, out, ["local_only"], rstar="edf_pull", invocation="B")
    assert st["resumed"] is True and st["invocation"] is None and st["process_wall_s"] is None

    def fit(invocation):
        return c.fit_rankers(
            tmp_path,
            [{"parent": 1}],
            {"source": "a" * 64},
            RankerConfig(epochs=2, threads=1),
            (2101,),
            train_fn=lambda ds, cfg, seed: ({"seed": seed}, []),
            save=lambda path, ens, cfg, meta: (
                path.parent.mkdir(parents=True, exist_ok=True),
                path.write_text(json.dumps(ens)),
            ),
            load=lambda path: json.loads(path.read_text()),
            dataset=lambda rows, t: rows,
            invocation=invocation,
        )

    _, _, per = fit("A")
    assert {m["invocation"] for m in per} == {"A"} and not any(m["resumed"] for m in per)
    _, _, per = fit("B")
    assert {m["invocation"] for m in per} == {"A"} and all(m["resumed"] for m in per)
    assert c.new_invocation() != c.new_invocation()


def test_a_rerun_loads_the_rankers_it_already_trained(tmp_path):
    """Training is C's costliest stage. A rerun loads each ranker it already trained on the same
    demonstrations (rows and partition), configuration and seed instead of training it again."""
    from oal.ranker.model import RankerConfig

    trained = []

    def train(ds, cfg, seed):
        trained.append(seed)
        return {"seed": seed}, []

    def save(path, ens, cfg, meta):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ens))

    def load(path):
        return json.loads(path.read_text())

    def fit(inputs, seeds=(2101, 2102)):
        return c.fit_rankers(
            tmp_path,
            [{"parent": 1}],
            inputs,
            RankerConfig(epochs=2, threads=1),
            seeds,
            train_fn=train,
            save=save,
            load=load,
            dataset=lambda rows, t: rows,
        )

    first = {"source": "a" * 64, "training": {"decisions": 1}}
    models, files, per = fit(first)
    assert len(trained) == 6 and not any(m["resumed"] for m in per)
    walls = [m["wall_s"] for m in per]
    again, files2, per = fit(first)
    assert len(trained) == 6 and all(m["resumed"] for m in per)
    assert again == models and files2 == files
    # The cost projection keeps the measured training time, not the time to load.
    assert [m["wall_s"] for m in per] == walls
    fit({**first, "training": {"decisions": 2}})
    assert len(trained) == 12
    fit({**first, "training": {"decisions": 2}}, seeds=(2101, 2103))
    assert len(trained) == 15


def test_a_refused_f_corpus_is_refused_before_r_star_age_rows_are_written(tmp_path, monkeypatch):
    """A rehearsal found run_c.sh --f-corpus writing 13 MB of R*age rows before it refused F's
    damaged train export. F's exports are opened before anything is generated."""
    calls = []

    def fake_rows(binary, items, salts, threads, out, **kw):
        calls.append(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
        return [], {}

    monkeypatch.setattr(c, "binary_identity", lambda b, r: {"sha256": "a" * 64})
    monkeypatch.setattr(c, "run_rows", fake_rows)
    f = tmp_path / "f"
    f.mkdir()
    (f / "freeze.json").write_text(json.dumps({"schema": "oal.f.freeze/3"}))
    args = c.argparse.Namespace(
        out=str(tmp_path / "out"),
        threads=1,
        bin="oal-judgment",
        split="dev",
        scored=False,
        parents=8,
        freeze=None,
        f_corpus=str(f),
        demo_parents=None,
        frozen_age=str(tmp_path / "age.json"),
        train_seeds="2101",
        epochs=1,
    )
    with pytest.raises(c.Refused, match="Experiment F's exports: F's train export: refused"):
        c.run(args)
    assert calls == [] and not (tmp_path / "out" / "rstar_age_rows.jsonl").exists()


def test_cs_held_back_files_fitted_on_fs_corpus_are_owner_only_when_written(tmp_path):
    """A rehearsal found C's learner lock, check 8 detail and model weights written 0644 and
    restricted only afterwards. Fitted on F's corpus, every file C creates while it writes
    them is owner-only from its creation; C's private development demonstrations are left as
    written, and the process's umask is restored."""
    from oal.ranker.model import RankerConfig

    def save(path, ens, cfg, meta):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("w")

    before = os.umask(0o022)
    try:
        for from_f, want_file, want_dir in ((True, 0o600, 0o700), (False, 0o644, 0o755)):
            out = tmp_path / str(from_f)
            out.mkdir()
            with c.owner_only(from_f):
                c.fit_rankers(
                    out,
                    None,
                    {"source": "x"},
                    RankerConfig(epochs=1),
                    [2101],
                    train_fn=lambda ds, cfg, s: (object(), None),
                    save=save,
                    load=lambda path: object(),
                    dataset=lambda fs, t: [],
                )
                (out / "check8_learner.json").write_text("{}")
            assert (out / "models").stat().st_mode & 0o777 == want_dir, from_f
            for f in [*(out / "models").iterdir(), out / "check8_learner.json"]:
                assert f.stat().st_mode & 0o777 == want_file, (from_f, f)
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(before)


def test_the_released_report_prints_no_host_name():
    """R13C-5: C's report.md, which is released, printed the machine's host name in its
    measured-cost block. The run records the CPU model and the thread count only, and an
    analysis written before still holding a host name is rendered without it."""
    a = _synthetic_analysis("eval", _f_corpus())
    a["timings_measured"] = {"threads": 20, "host": "box-seventeen", "cpu_model": "Some CPU"}
    md = c.render(a)
    assert "box-seventeen" not in md and '"host"' not in md
    assert '"threads": 20' in md and '"cpu_model": "Some CPU"' in md
