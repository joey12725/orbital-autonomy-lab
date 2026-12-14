"""Experiment C analysis and pipeline (oal.program.c_judgment).

Synthetic numbers here are test fixtures only; no result is pinned. The native tests run
`oal-judgment` when it is built (OAL_JUDGMENT_BIN, or CARGO_TARGET_DIR/release) and skip
otherwise."""

from __future__ import annotations

import os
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


def test_verdicts_refuse_development_and_reduced_tiers():
    parents = list(range(40))
    rng = np.random.default_rng(0)
    tab = _tab(parents, 0.3)
    for p in parents:  # a little noise so intervals have width
        for cell in c.STALE_MISLEADING:
            tab["ranker_full"][p][cell] += rng.normal(0, 0.01)
    tab["ranker_no_fresh"] = tab["ranker_full"]  # freshness removal costs nothing here
    ci = c.intervals(c.contrast_values(tab, parents, "rstar_age"), resamples=2000)
    ev = c.evidence(ci, hard=0)
    assert ev["parts"]["c1_five_point_rule"] and ev["parts"]["c4_positive_lower_above_zero"]
    assert ev["parts"]["c3_lower_above_zero"]
    assert not ev["parts"]["c2_lower_above_zero"]
    assert not ev["useful_judgment"]
    ok = {"a": True}
    assert c.verdict("dev", 1024, ev, ok).startswith("development only")
    assert c.verdict("eval", 256, ev, ok).startswith("pilot")
    assert c.verdict("eval", 1024, ev, {"a": False}).startswith("no mechanism verdict")
    assert c.verdict("eval", 1024, ev, ok).startswith("beneficial overall")


def _binary() -> Path | None:
    cands = [os.environ.get("OAL_JUDGMENT_BIN")]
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
