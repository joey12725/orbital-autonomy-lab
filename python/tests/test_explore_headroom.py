"""The exploratory headroom map (python/oal/explore, outside OAL-CPU-01)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from oal import explore
from oal.explore import bounds, judgment, rollout, tables


def test_the_package_says_it_is_exploratory_and_outside_the_protocol():
    doc = explore.__doc__
    assert "Exploratory" in doc and "Outside protocol OAL-CPU-01" in doc
    assert explore.LABEL == "simulated, development, exploratory"


def test_halves_are_keyed_and_balanced():
    h = bounds.halves(31)
    assert sorted(np.bincount(h).tolist()) == [15, 16]
    assert (h == bounds.halves(31)).all()
    assert (h != bounds.halves(31, seed=1)).any()


def test_crossfitting_removes_the_winners_curse_on_pure_noise():
    # Six options with the same true mean: any "best option per context" is noise.
    oracle, inside, cross = [], [], []
    for k in range(40):
        v = np.random.default_rng(k).normal(0.6, 0.15, size=(30, 9, 6))
        oracle.append(bounds.oracle_gain(v, 3).mean())
        inside.append(bounds.insample_gain(v, 3).mean())
        cross.append(bounds.crossfit_gain(v, 3, bounds.halves(30, k))[0].mean())
    assert np.mean(oracle) > np.mean(inside) > 0.03
    assert abs(np.mean(cross)) < 0.01


def test_crossfitting_keeps_a_real_per_context_gain():
    rng = np.random.default_rng(8)
    v = rng.normal(0.5, 0.05, size=(40, 4, 3))
    v[:, 2, 1] += 0.2  # option 1 is truly better in context 2
    gain, picks = bounds.crossfit_gain(v, 0)
    assert picks[:, 2].tolist() == [1, 1]
    assert 0.03 < gain.mean() < 0.08
    iv = bounds.interval(gain)
    assert iv["lower"] > 0 and iv["n"] == 40


def test_an_exact_tie_keeps_the_baseline():
    v = np.full((6, 2, 3), 0.5)
    assert bounds.best_per_context(v, 2).tolist() == [2, 2]
    assert bounds.crossfit_gain(v, 2)[0].tolist() == [0.0] * 6


def test_the_tree_finds_a_threshold_and_scores_out_of_sample():
    rng = np.random.default_rng(9)
    x = rng.uniform(0, 1, size=(400, 3))
    y = np.where(x[:, 1] > 0.6, 0.2, -0.1) + rng.normal(0, 0.01, 400)
    tree = bounds.fit_tree(x, y, depth=1, min_leaf=20, bins=9)
    assert tree["feature"] == 1 and 0.5 <= tree["threshold"] <= 0.7
    pred = bounds.predict_tree(tree, np.array([[0.0, 0.9, 0.0], [0.0, 0.1, 0.0]]))
    assert pred[0] > 0.15 and pred[1] < -0.05
    assert "x1 <=" in bounds.describe_tree(tree, ["x0", "x1", "x2"])
    # As a selector: option 1 beats the baseline only where the visible feature is high.
    f = rng.uniform(0, 1, size=(40, 5, 1))
    v = np.zeros((40, 5, 2))
    v[:, :, 1] = np.where(f[:, :, 0] > 0.5, 0.1, -0.1)
    gain, _ = bounds.tree_gain(f, v, 0, depth=1, min_leaf=5)
    assert gain.mean() == pytest.approx(0.1 * (f[:, :, 0] > 0.5).mean(), abs=0.01)


def test_the_rollout_choice_keeps_the_rule_on_a_tie_and_avoids_violations():
    assert rollout.pick_best([0, 1, 2], [0.5, 0.5, 0.5], [False] * 3, 2) == 2
    assert rollout.pick_best([0, 1, 2], [0.5, 0.7, 0.6], [False] * 3, 2) == 1
    assert rollout.pick_best([0, 1, 2], [0.5, 0.9, 0.6], [False, True, False], 0) == 2
    assert rollout.pick_best([0, 1], [0.5, 0.9], [True, True], 0) == 0


@pytest.mark.parametrize("seed", [100000, 210000, 310500, 400010, 510000, 9000001])
def test_only_development_parents_are_accepted(seed):
    with pytest.raises(ValueError, match="not a development parent"):
        rollout.check_dev_seed(seed)


def test_development_ranges_match_the_seed_registry():
    from oal.program import seeds as registry

    rollout.check_dev_seed(10000)
    rollout.check_dev_seed(1999)
    held = {n["name"]: n for n in registry.load()["namespace"] if n["held_out"]}
    for name, (lo, hi) in rollout.DEV_RANGES.items():
        assert name not in held
        for n in held.values():
            assert hi <= n["start"] or lo >= n["stop"]
    lo, hi = judgment.DEV_PARENTS
    assert all(hi <= n["start"] or lo >= n["stop"] for n in held.values())


def test_a_table_must_be_complete():
    rows = [
        {"seed": 1, "policy": "a", "cell": "x", "v": 0.5},
        {"seed": 1, "policy": "b", "cell": "x", "v": 0.7},
        {"seed": 2, "policy": "a", "cell": "x", "v": 0.4},
    ]
    with pytest.raises(ValueError, match="incomplete"):
        tables.table(rows, ["a", "b"], lambda r: r["cell"], "v")
    v, seeds, ctxs = tables.table(rows[:2], ["a", "b"], lambda r: r["cell"], "v")
    assert v.shape == (1, 1, 2) and seeds == [1] and ctxs == ["x"]


def _judgment_row(parent, cell, shares, rule_idx, menu=judgment.ACTIONS):
    """A synthetic judgment row: `shares[action][salt]` for the actions of `menu`."""
    return {
        "parent": parent,
        "cell": cell,
        "weight_ppm": 125000,
        "focal": {
            "menu": list(menu),
            "time_us": 450_000_000,
            "advert_f": {"sampled_us": 360_000_000, "backlog_us": 0, "spare_slots": 2, "queue": 0},
            "advert_d": {"sampled_us": 448_000_000, "backlog_us": 9, "spare_slots": 1, "queue": 0},
            "others": 3,
            "value": 7,
        },
        "rules": {"age": rule_idx, "plain": rule_idx},
        "tensors": {"full": {"candidates": np.zeros((8, 18)).tolist()}},
        "outcomes": {
            str(a): [{"salt": s, "share": x, "hard_violations": 0} for s, x in per.items()]
            for a, per in enumerate(shares)
        },
    }


def test_judgment_bounds_separate_hindsight_from_a_choice_made_on_other_salts():
    # Action 2 looks best on the realized future only; on the re-keyed futures every action
    # ties, so the cross-fitted choice keeps the rule and gains nothing.
    rows0, rows4 = [], []
    for p in range(300000, 300008):
        for c in judgment.CELLS:
            lucky = [{0: 0.5}, {0: 0.5}, {0: 0.9}, {0: 0.5}]
            flat = [{s: 0.5 for s in (1, 2, 3, 4)} for _ in range(4)]
            rows0.append(_judgment_row(p, c, lucky, 0))
            rows4.append(_judgment_row(p, c, flat, 0))
    res = judgment.analyse(rows0, rows4, "age", "plain")
    assert res["oracle_upper"]["estimate"] == pytest.approx(40.0)
    assert res["salt_crossfit"]["estimate"] == pytest.approx(0.0)
    assert res["realized_after_salts"]["estimate"] == pytest.approx(0.0)
    assert res["rule_weighted_share"] == pytest.approx(0.5)
    rows0[0]["parent"] = rows4[0]["parent"] = 310000
    with pytest.raises(SystemExit, match="development"):
        judgment.analyse(rows0, rows4, "age", "plain")


def test_a_compared_rule_is_reported_against_the_rule_and_the_oracle():
    # The salt-0 rows carry a third rule that picks action 2, the best on the realized future.
    rows0, rows4 = [], []
    for p in range(300000, 300008):
        for c in judgment.CELLS:
            r0 = _judgment_row(p, c, [{0: 0.5}, {0: 0.5}, {0: 0.9}, {0: 0.5}], 0)
            r0["rules"]["other"] = 2
            rows0.append(r0)
            rows4.append(_judgment_row(p, c, [{s: 0.5 for s in (1, 2, 3, 4)}] * 4, 0))
    plain = judgment.analyse(rows0, rows4, "age", "plain")
    res = judgment.analyse(rows0, rows4, "age", "plain", ("other",))
    other = res.pop("compared_rules")["other"]
    assert res == plain and "compared_rules" not in plain
    assert other["weighted_share"] == pytest.approx(0.9)
    assert other["minus_rule"]["estimate"] == pytest.approx(40.0)
    assert other["oracle_upper_over_it"]["estimate"] == pytest.approx(0.0)
    # A rule both files carry must agree; the analysed rules must be in both.
    rows4[0]["rules"]["age"] = 1
    with pytest.raises(ValueError, match="disagree"):
        judgment.analyse(rows0, rows4, "age", "plain")
    rows4[0]["rules"] = {"plain": 0}
    with pytest.raises(ValueError, match="disagree"):
        judgment.analyse(rows0, rows4, "age", "plain")


def test_a_row_is_decisive_only_when_some_action_on_its_menu_is_worse():
    # Menus without `defer`: three actions. Where all three tie in both salt blocks the row is
    # not decisive, however many canonical actions are missing from the menu.
    menu = judgment.ACTIONS[:3]
    rows0, tied, split = [], [], []
    for p in range(300000, 300008):
        for c in judgment.CELLS:
            rows0.append(_judgment_row(p, c, [{0: 0.5}] * 3, 0, menu))
            tied.append(_judgment_row(p, c, [{s: 0.5 for s in (1, 2, 3, 4)}] * 3, 0, menu))
            better = [{1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5}, {1: 0.9, 2: 0.9, 3: 0.5, 4: 0.5}]
            split.append(_judgment_row(p, c, [*better, better[0]], 0, menu))
    res = judgment.analyse(rows0, tied, "age", "plain")
    assert res["decisive_rows"] == 0 and res["best_set_differs_between_salt_blocks"] == 0
    # Action 1 is best on salts 1-2 only: decisive in one block, and the best sets differ.
    res = judgment.analyse(rows0, split, "age", "plain")
    assert res["decisive_rows"] == len(split)
    assert res["best_set_differs_between_salt_blocks"] == len(split)


def _incident_rows(success):
    """Synthetic Experiment B rows: `success[policy](seed, workload, gap)` -> bool."""
    rows = []
    for seed in range(200000, 200006):
        for workload in ("light", "heavy"):
            for gap in (0.0, 60.0, 120.0):
                for policy in tables.RESPONSES:
                    rows.append(
                        {
                            "seed": seed,
                            "policy": policy,
                            "workload": workload,
                            "regime": "reserved",
                            "deadline_mode": "fixed",
                            "gap_minutes": gap,
                            "hidden_cause": "late",
                            "success": success[policy](seed, workload, gap),
                        }
                    )
    return rows


def test_the_response_baseline_is_the_best_single_policy_unless_one_is_fixed(tmp_path):
    import json

    success = {
        "trust": lambda s, w, g: False,
        "retry_immediately": lambda s, w, g: w == "light" or s % 3 == 0,
        "query_first": lambda s, w, g: False,
        "query_deadline": lambda s, w, g: g < 120 or (w == "light" and s % 2 == 0),
    }
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in _incident_rows(success)))
    out = tmp_path / "best.json"
    assert tables.main(["response", "--rows", str(rows), "--out", str(out)]) == 0
    best = json.loads(out.read_text())
    assert "fixed_baseline" not in best
    assert best["slices"]["all 48 cells"]["baseline"] == "query_deadline"
    assert best["slices"]["light"]["baseline"] == "retry_immediately"
    out = tmp_path / "retry.json"
    argv = ["response", "--rows", str(rows), "--baseline", "retry_immediately", "--out", str(out)]
    assert tables.main(argv) == 0
    fixed = json.loads(out.read_text())
    assert fixed["fixed_baseline"] == "retry_immediately"
    assert {e["baseline"] for e in fixed["slices"].values()} == {"retry_immediately"}
    # Against a weaker baseline the hindsight oracle can only be larger.
    for name, e in fixed["slices"].items():
        assert e["oracle_upper"]["estimate"] >= best["slices"][name]["oracle_upper"]["estimate"]
    with pytest.raises(SystemExit):
        tables.main(["response", "--rows", str(rows), "--baseline", "nope", "--out", str(out)])


def _native():
    try:
        from oal.env import native_available
        from oal.program.f_corpus import oal_binary

        return native_available() and oal_binary().exists()
    except Exception:  # noqa: BLE001 - any import failure means "no native engine here"
        return False


@pytest.mark.skipif(not _native(), reason="needs the native module and an oal binary")
def test_the_rollout_oracle_reproduces_the_rule_and_never_does_worse_without_noise():
    from oal.program.f_corpus import generate_manifest, oal_binary

    rule = rollout.rstar_spec()
    seed, family, regime = 10000, "prereg_a1", "c02_ample"
    manifest = generate_manifest(oal_binary(), rollout.family_file(family), family, regime, seed)
    base = rollout.episode(manifest, seed, rule, None)
    again = rollout.episode(manifest, seed, rule, None)
    assert base["digest"] == again["digest"] and base["continuations"] == 0
    log: list = []
    oracle = rollout.episode(manifest, seed, rule, rollout.MODES["clair"], log=log)
    # A1 has no hidden randomness: one step of lookahead with the rule finishing the episode
    # cannot lose to the rule.
    assert oracle["split_share"] >= base["split_share"] - 1e-12
    assert oracle["focal_decisions"] > 0 and oracle["continuations"] > 0
    assert oracle["hard_violations"] == 0
    if oracle["changed"] == 0:
        assert oracle["digest"] == base["digest"]
    nested = rollout.episode(manifest, seed, rule, rollout.MODES["clair"], nested=True)
    assert nested["split_share"] >= base["split_share"] - 1e-12
    for _barrier, x, gain in log:
        assert np.isfinite(x).all() and np.isfinite(gain)
    task = {"seed": 100000, "family": family, "regime": regime, "rule": rule, "modes": []}
    with pytest.raises(ValueError, match="not a development parent"):
        rollout.run_task(task)
    assert Path(os.environ.get("OAL_BIN", oal_binary())).exists()
