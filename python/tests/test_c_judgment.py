"""Experiment C analysis and pipeline (oal.program.c_judgment).

Synthetic numbers here are test fixtures only; no result is pinned. The native tests run
`oal-judgment` when it is built (OAL_JUDGMENT_BIN, or CARGO_TARGET_DIR/release) and skip
otherwise."""

from __future__ import annotations

import json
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
    f = _f_corpus()
    assert c.verdict("dev", 1024, ev, ok, f).startswith("development only")
    assert c.verdict("eval", 256, ev, ok, f).startswith("pilot")
    assert c.verdict("eval", 1024, ev, {"a": False}, f).startswith("no mechanism verdict")
    assert c.verdict("eval", 1024, ev, ok, f).startswith("beneficial overall")


def _f_corpus(**over):
    """A training-corpus provenance that meets section 4 (a fixture: no such corpus exists)."""
    d = {
        "source": c.F_CORPUS_SOURCE,
        "f_corpus_manifest_sha256": "ab" * 32,
        "f_production": True,
        "f_audited": True,
        "f_judgment_stratum": True,
        "training_decisions": c.REGISTERED_TRAINING_DECISIONS,
    }
    return d | over


def _strong_evidence():
    names = sorted(
        (
            "c1_full_minus_rule_weighted",
            "c2_full_minus_no_fresh_weighted",
            "c3_full_minus_no_msgs_weighted",
            "c4_full_minus_rule_stale_misleading",
            "c5_advantage_stale_misleading_minus_fresh_accurate",
        )
    )
    return c.evidence({k: {"estimate": 6.0, "lower": 1.0, "upper": 11.0} for k in names}, 0)


def test_a_full_tier_without_the_frozen_f_corpus_is_a_pilot_not_a_verdict():
    """judgment-1: F ruling 6 and deviation 54 make C a pilot unless its rankers were trained
    on the frozen, audited F corpus with a judgment stratum, whatever the number of parents."""
    ev = _strong_evidence()
    assert ev["useful_judgment"]
    ok = {"a": True}
    private = c.private_corpus(4096, {"train": 2887, "dev": 603, "test": 606})
    for corpus in (private, None, {}):
        v = c.verdict("eval", c.FULL_EVAL_PARENTS, ev, ok, corpus)
        assert v.startswith("pilot") and "no confirmatory verdict" in v, v
    assert "Experiment F corpus" in c.verdict("eval", 1024, ev, ok, private)
    for over in (
        {"f_production": False},
        {"f_audited": False},
        {"f_judgment_stratum": False},
        {"f_corpus_manifest_sha256": None},
        {"training_decisions": 2887},
    ):
        assert c.verdict("eval", 1024, ev, ok, _f_corpus(**over)).startswith("pilot"), over
    assert c.verdict("eval", 1024, ev, ok, _f_corpus()).startswith("evidence for useful")
    # The study status of every row and table follows the same rule.
    for split, n in (("dev", 128), ("eval", 1024), ("eval", 256)):
        assert c.study_status(split, n, private) == "pilot"
    assert c.study_status("dev", 128, _f_corpus()) == "development"
    assert c.study_status("eval", 512, _f_corpus()) == "pilot"
    assert c.study_status("eval", 1024, _f_corpus()) == "scored"


def _synthetic_run(n_parents=12):
    """Synthetic eval rows and policy rows (fixtures; no result): the ranker gains in stale
    misleading cells."""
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
            for name in ("rstar_age", "local_only"):
                prows.append(c._policy_row(r, name, None, None, r["rules"][c.age_spec(500)]))
            for t in c.TREATMENTS:
                for seed in (2101, 2102):
                    pick = 1 + int(rng.random() < 0.5)
                    prows.append(c._policy_row(r, f"ranker_{t}", t, seed, pick))
    return rows, prows


def _synthetic_analysis(split="eval", corpus=None):
    rows, prows = _synthetic_run()
    corpus = corpus or c.private_corpus(4096, {"train": 2887, "dev": 603, "test": 606})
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
    extra = {"rstar_age": c.age_comparison(rows, "edf_pull")}
    return c.analyse(
        rows, prows, split, "rstar_age", {}, th, [], {"decisions": 0}, {"threads": 1}, extra, corpus
    )


def test_every_table_reads_pilot_and_the_report_says_what_the_rankers_were_trained_on():
    """judgment-1 and judgment-2: the analysis and report.md label every table pilot, describe
    the private demonstration set as such (never as the protocol's demonstrations) and say the
    scored run trains its own models and thresholds."""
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
        text = c.render(a)
        assert "protocol's demonstrations" not in text and "protocol run" not in text
        assert "study_status: **pilot**" in text
        assert "private Experiment C demonstration set" in text
        assert "3,584" in text and "F ruling 6" in text
        assert "trained and chosen inside this run" in text and "manifest.json" in text
        assert "pilot reading, not a confirmatory result" in text
        table_rows = [
            ln
            for ln in text.splitlines()
            if ln.startswith("| ") and not ln.startswith(("| Contrast |", "| Policy |", "| Spec |"))
        ]
        assert table_rows and all(ln.endswith("| pilot |") for ln in table_rows)
    assert _synthetic_analysis("eval")["verdict"].startswith("pilot: rankers not trained")


def test_the_eval_guard_does_not_call_the_private_set_the_protocols():
    with pytest.raises(SystemExit) as e:
        c.main(["run", "--split", "eval", "--out", "x", "--bin", "x", "--demo-parents", "64"])
    msg = str(e.value)
    assert "protocol's demonstrations" not in msg
    assert "private demonstration set" in msg and "pilot" in msg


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


def test_the_run_manifest_hashes_the_models_and_the_thresholds(tmp_path):
    """judgment-2: manifest.json records every model file's and the threshold triples' hashes,
    written before evaluation, and the training corpus."""
    (tmp_path / "models").mkdir()
    files = {}
    for t in c.TREATMENTS:
        f = tmp_path / "models" / f"ranker_{t}_s2101.pt"
        f.write_bytes(t.encode())
        files[f"ranker_{t}_s2101"] = f
    (tmp_path / "demo_rows.jsonl").write_text("{}\n")
    th = {t: {"std_max": 0.025, "margin_min": 0.0, "trouble_max": 0.1} for t in c.TREATMENTS}
    corpus = c.private_corpus(64, {"train": 40, "dev": 12, "test": 12})
    age = {"rstar_age": "edf_pull_age[b=0.5]", "family_digest": "f" * 64, "binary": {}}
    m = c.run_manifest("dev", "pilot", _identity(), age, corpus, tmp_path, files, th, {})
    assert m["schema"] == c.MANIFEST_SCHEMA and m["study_status"] == "pilot"
    assert m["trained_in_run"] and m["fitted_before_evaluation"]
    assert m["training_corpus"]["source"] == c.PRIVATE_SOURCE
    for k, f in files.items():
        assert m["models"][k]["sha256"] == c.file_sha256(f)
    assert m["thresholds_sha256"] == c.thresholds_sha256(th)
    th2 = th | {"full": th["full"] | {"std_max": 0.05}}
    assert c.thresholds_sha256(th2) != m["thresholds_sha256"]
    assert m["binary"]["sha256"] == "b" * 64 and m["frozen_rstar"]["rstar"] == "edf_pull"
    c.write_manifest(tmp_path, m)
    assert (tmp_path / "manifest.json").is_file()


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
    stream = {int(x) for x in demo_seeds(range(c.DEFAULT_DEMO_PARENTS))}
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


def test_the_held_out_run_refuses_to_start_without_a_sealed_f_corpus(tmp_path):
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
    with pytest.raises(SystemExit, match="sealed production corpus: no Experiment F"):
        c.main(base)
    f = tmp_path / "f"
    f.mkdir()
    (f / "freeze.json").write_text(
        json.dumps(_f_freeze(profile="development", status="development"))
    )
    with pytest.raises(SystemExit, match="development corpus"):
        c.main([*base, "--f-corpus", str(f)])
    (f / "freeze.json").write_text(json.dumps(_f_freeze(sealed={})))
    with pytest.raises(SystemExit, match="not sealed"):
        c.main([*base, "--f-corpus", str(f)])
    # Another build's record is refused first.
    rec["binaries_sha256"]["oal-judgment"] = "0" * 64
    (tmp_path / "freeze.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="not this binary"):
        c.main([*base, "--f-corpus", str(f)])
    assert not (tmp_path / "out" / "eval_rows.jsonl").exists()


def test_c_never_trains_or_validates_on_a_parent_f_seals():
    """Program review F1: no parent Experiment F assigns to its test split or its hardware
    holdout trains a C ranker or chooses a threshold. C's partition is F's own assignment
    (f_corpus.assign, a held-out family taking the whole parent), not split_of alone. Pure
    hashing: no parent is generated."""
    from oal.program import f_corpus as F

    cfg = F.load_config()
    for split in ("dev", "eval"):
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

    def fake_rows(binary, items, salts, threads, out, rules=None, rstar=None):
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
    )
    with pytest.raises(Stop):
        c.run(args)
    cfg = F.load_config()
    got = seen["parents"]
    assert got and len(got) < 200
    for p in got:
        a = F.assign(cfg, str(p))
        assert a.kind == "ordinary" and a.split in ("train", "dev"), (p, a)


def test_with_fs_frozen_corpus_its_train_and_dev_partitions_are_the_source(tmp_path):
    """Once F's corpus is frozen and sealed, C reads F's train and dev partitions from its
    parents.json, refusing a file that is not the one F's freeze record hashes."""
    f = tmp_path / "f"
    f.mkdir()
    doc = {"splits": {"train": [5, 3], "dev": [7], "test": [9], "holdout-hardware": [11]}}
    (f / "parents.json").write_text(json.dumps(doc))
    freeze = _f_freeze(inputs={"parents_sha256": c.file_sha256(f / "parents.json")})
    (f / "freeze.json").write_text(json.dumps(freeze))
    rec = c.f_corpus_record(f)
    assert rec["problems"] == []
    parts, source = c.demonstration_partition("eval", None, rec)
    assert parts == {"train": [5, 3], "dev": [7], c.SEALED: []} and "frozen" in source
    (f / "parents.json").write_text(json.dumps({"splits": {"train": [9]}}))
    with pytest.raises(c.Refused, match="parents_sha256"):
        c.demonstration_partition("eval", None, rec)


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
            train=train,
            save=save,
            load=load,
            dataset=lambda rows, t: rows,
        )

    first = {"demo_rows_sha256": "a" * 64, "train_parents": [1]}
    models, files, per = fit(first)
    assert len(trained) == 6 and not any(m["resumed"] for m in per)
    walls = [m["wall_s"] for m in per]
    again, files2, per = fit(first)
    assert len(trained) == 6 and all(m["resumed"] for m in per)
    assert again == models and files2 == files
    # The cost projection keeps the measured training time, not the time to load.
    assert [m["wall_s"] for m in per] == walls
    fit({**first, "train_parents": [1, 2]})
    assert len(trained) == 12
    fit({**first, "train_parents": [1, 2]}, seeds=(2101, 2103))
    assert len(trained) == 15


def test_a_held_out_rerun_never_refits_after_its_evaluation(tmp_path):
    """The manifest fixes the demonstrations, models and thresholds before any evaluation row
    exists. A rerun whose fit differs from the recorded one once evaluation rows exist is
    named, and a held-out run refuses it."""
    m = {"demo_rows_sha256": "a", "models": {"x": {"sha256": "b"}}, "thresholds": {"full": 1}}
    assert c.refitted_after_evaluation(tmp_path, m) == []
    c.write_manifest(tmp_path, m)
    assert c.refitted_after_evaluation(tmp_path, {**m, "models": {}}) == []
    (tmp_path / "eval_rows.jsonl").write_text("{}\n")
    assert c.refitted_after_evaluation(tmp_path, m) == []
    assert c.refitted_after_evaluation(tmp_path, {**m, "models": {}}) == ["models"]
    assert c.refitted_after_evaluation(tmp_path, {**m, "thresholds": {"full": 2}}) == ["thresholds"]
