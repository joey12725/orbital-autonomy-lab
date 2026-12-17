"""What a sceptical reader of the program evidence report needs to see (oal.program.report):
F's sealed values after the model lock, D's intervals, C's validity conditions, readable
figures and tables, labelled engineering measurements and interrupted launches. Every row and
number here is a synthetic test fixture; none is a result."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from oal.program import report as rp

FIXTURE = "synthetic test fixture, not a result"
DRYRUN_TEXT = "weighted 20 versus fresh-process 10+10 exact resume on the frozen rows (dryrun.json)"
DATASET = "a" * 64


# Inline tags join their text as a reader sees it; every other tag separates words.
INLINE = r"</?(?:strong|em|code|span|a|abbr|sup|sub|b|i|small)\b[^>]*>"


def _text(html: str) -> str:
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", " ", html, flags=re.DOTALL)
    t = re.sub(INLINE, "", t)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


# ---------------------------------------------------------------------------------- F


def _f_run(d: Path, *, gate_value: int = 4321, baseline_rows: int = 777) -> dict:
    """A frozen production F run directory with a sealed document (fixture values), bound to
    the configuration and the planned contenders as the sealed builder releases them."""
    from oal.program import f_audit, f_corpus, f_seal

    cfg = f_corpus.load_config()

    d.mkdir(parents=True, exist_ok=True)
    (d / "rows.jsonl").write_text(json.dumps({"evidence": FIXTURE}) + "\n")
    stats = {"rows": baseline_rows, "parents": 11, "strict": 0.25, "set": 0.5}
    stats |= {"rule_agree": 0.125, "share_regret": 0.0625, "receipt_regret": 0.03125}
    stats |= {"unsafe": 0.0, "missing": 0.0, "invalid": 0.0}
    sealed_doc = {
        "rental_gates": {
            "checks": {"test_decisive": {"min": 150, "pass": True, "value": gate_value}}
        },
        "baselines": {
            "majority_type": "defer",
            "table": {"test": {"decisive": {b: dict(stats) for b in ("majority", "rule")}}},
        },
    }
    freeze = {
        "schema": f_audit.FREEZE_SCHEMA,
        "status": "frozen",
        "profile": "production",
        "tier": "full",
        "quotas_met": {"all": True, "cells": {}},
        "exports": {"qwen": {"dataset_sha256": DATASET}},
        "rental": {
            "decision": "no-go",
            "scope": "a pass permits consideration for imitation research alone",
            "corpus_gates": {"checks": {"test_decisive": {"min": 150, "pass": True}}, "pass": True},
            "conditions": {"production_status_frozen": True},
            "unverified": [DRYRUN_TEXT, "fresh quote within the ceilings"],
        },
        "sealed": f_seal.write_sealed(d, sealed_doc),
        "config": {"sha256": f_seal.config_sha256(cfg)},
        "model_lock": {"planned_contenders": list(f_seal.planned_contenders(cfg))},
    }
    (d / "freeze.json").write_text(json.dumps(freeze))
    return freeze


def _contenders() -> dict:
    from oal.program import f_corpus, f_seal

    names = f_seal.planned_contenders(f_corpus.load_config())
    locked = {k: {"fixture": FIXTURE} for k in f_seal.LOCKED_FIELDS}
    # C's entry is never written by hand (it is recomputed from C's learner lock, which this
    # fixture has none of): C is withdrawn here and a language-model contender locked.
    other = [n for n in names if n != f_seal.C_CONTENDER]
    out = {other[0]: {"status": "locked", "seeds": [1, 2, 3], **locked}}
    for n in [f_seal.C_CONTENDER, *other[1:]]:
        out[n] = {"status": "withdrawn", "irrevocable": True, "reason": FIXTURE}
    return out


def test_f_publishes_its_sealed_values_only_after_the_lock_and_a_logged_unsealing(tmp_path):
    """Ruling C: pass/fail only until the model lock; after the lock and a logged unsealing the
    report verifies the commitment and publishes the gate values, the contenders and the
    four-baseline table, and its caption says which state it is in."""
    from oal.program import f_corpus, f_seal

    d = tmp_path / "f" / "eval"
    _f_run(d)
    s = rp.FStudy("")

    def page() -> tuple[str, str]:
        frags = s.tables(d)
        return " ".join(f.html for f in frags), " ".join(f.caption for f in frags)

    html, cap = page()
    assert "4321" not in html and "777" not in html and "no model lock" in cap
    assert "baseline" not in html
    f_seal.write_lock(d, _contenders())
    html, cap = page()
    assert "4321" not in html and "777" not in html
    assert "no unsealing is logged" in cap
    f_seal.unseal(d, f_corpus.load_config(), command="baselines")
    html, cap = page()
    assert "4321" in html and "777" in html and "Values unsealed after the model lock" in cap
    assert "withdrawn" in html and FIXTURE in html  # every contender, with its reason
    assert "sealed until the model lock" not in cap
    # Contents that no longer match the released commitment are never shown.
    sealed = d / f_seal.SEALED_FILE
    sealed.write_bytes(sealed.read_bytes().replace(b"4321", b"4322"))
    html, cap = page()
    assert "4322" not in html and "do not verify" in cap


def test_f_states_the_pending_lock_with_verified_fields_only(tmp_path):
    """The adviser's statement while the joint model lock is incomplete: the audit status, the
    registered quotas, the commitment verified against the sealed files, C's own learner lock
    (status and digest, fitted on this freeze), the three language-model contenders pending
    because no rental is authorized and none withdrawn, no unsealing, and nothing protected.
    A field that does not verify is said not to; a complete lock ends the statement."""
    from oal.program import c_lock, f_seal

    d = tmp_path / "f" / "eval"
    freeze = _f_run(d)
    freeze["tier_quotas"] = {"train": 3584, "dev": 768, "test": 768, "holdout": 512}
    (d / "freeze.json").write_text(json.dumps(freeze))
    s = rp.FStudy("")
    commit = freeze["sealed"]["commitment"]
    (block, *rest) = s.not_scored(d)
    assert rest == [] and block.heading == "Status of the sealed values"
    text = rp.note_text(block)
    for want in (
        "F production audit complete: the production corpus is frozen.",
        (
            "The frozen quotas are 3,584 training, 768 development, 768 ordinary test and 512 "
            "hardware holdout decisions."
        ),
        f"The commitment is {commit}, verified against the sealed files.",
        "Outcome-dependent checks are shown as pass or fail only.",
        "The C ranker has no learner lock yet and is separate from the joint F model lock.",
        "Qwen3.5 0.8B, 2B and 4B remain pending because no GPU rental has been authorized.",
        "None has been withdrawn.",
        "The joint lock is incomplete and no unsealing has occurred.",
        (
            "Gate values, label statistics, four baselines, test and hardware results, ranker "
            "offline score and offline calibration remain sealed. Rental is no-go."
        ),
        (
            "C's native result concerns separate judgment parents and the prespecified "
            "five-point margin only."
        ),
    ):
        assert want in text, want
    assert "4321" not in text and "777" not in text  # nothing sealed is shown
    # C's own learner lock, fitted on this freeze: its status and digest.
    c_dir = tmp_path / "c" / "eval"
    c_dir.mkdir(parents=True)
    doc = c_lock.build(
        profile="production",
        source={
            "freeze_sha256": rp.sha256_file(d / "freeze.json"),
            "sealed_commitment": commit,
        },
        training={},
        rules={},
        build={},
        learner={},
        preprocessing={"fixture": FIXTURE},
        models={"full_2101": {"fixture": FIXTURE}},
        thresholds={"full": {"std_max": 0.05, "margin_min": 0.0, "trouble_max": 1.0}},
        tables={},
        selection_rule=FIXTURE,
        check8={"status": "pass"},
    )
    (c_dir / c_lock.LOCK_FILE).write_text(json.dumps(doc))
    text = rp.note_text(s.not_scored(d)[0])
    assert (
        "The C ranker is locked by its own learner lock (content digest, lock_sha256: "
        f"{doc['lock_sha256']}, fitted "
        "on this freeze's corpus) and is separate from the joint F model lock." in text
    )
    (c_dir / c_lock.LOCK_FILE).write_text(json.dumps(doc | {"thresholds": {}}))
    assert "has a learner lock that does not verify" in rp.note_text(s.not_scored(d)[0])
    # A quota or commitment that does not verify is never stated as verified.
    sealed = d / f_seal.SEALED_FILE
    good = sealed.read_bytes()
    sealed.write_bytes(good.replace(b"4321", b"4322"))
    text = rp.note_text(s.not_scored(d)[0])
    assert f"The released commitment {commit} does not verify" in text and "4322" not in text
    sealed.write_bytes(good)
    (d / "freeze.json").write_text(json.dumps(freeze | {"tier_quotas": {"train": 1792}}))
    assert "The released quotas are not the registered" in rp.note_text(s.not_scored(d)[0])
    (d / "freeze.json").write_text(json.dumps(freeze))
    # A complete lock bound to this freeze: the pending statement is gone.
    (c_dir / c_lock.LOCK_FILE).unlink()
    f_seal.write_lock(d, _contenders())
    assert not any("remain pending" in n for n in s.not_scored(d))


def test_f_statement_withdraws_nothing_on_a_lock_that_does_not_verify(tmp_path):
    """Only a verified model lock withdraws a contender. A lock bound to another freeze, one
    with a revocable withdrawal and a partial one all leave every language-model contender
    pending, and the statement says the lock exists and does not verify."""
    from oal.program import f_seal

    d = tmp_path / "f" / "eval"
    _f_run(d)
    s = rp.FStudy("")
    f_seal.write_lock(d, _contenders())
    good = json.loads((d / f_seal.LOCK_FILE).read_text())
    withdrawn = [n for n, c in good["contenders"].items() if c["status"] == "withdrawn"]
    other_freeze = json.loads(json.dumps(good))
    other_freeze["corpus"]["freeze_sha256"] = "b" * 64
    revocable = json.loads(json.dumps(good))
    revocable["contenders"][withdrawn[-1]]["irrevocable"] = False
    partial = json.loads(json.dumps(good))
    del partial["contenders"][next(n for n in good["contenders"] if n not in withdrawn)]
    for lock in (other_freeze, revocable, partial):
        (d / f_seal.LOCK_FILE).write_text(json.dumps(lock))
        assert rp.f_disclosure(d, json.loads((d / "freeze.json").read_text())).state == (
            rp.F_REFUSED
        )
        text = rp.note_text(s.not_scored(d)[0])
        assert "None has been withdrawn." in text and "Withdrawn:" not in text, text
        assert "model_lock.json) exists but does not verify" in text, text
        assert "locks and withdraws nothing" in text
        assert "remain pending because no GPU rental has been authorized" in text


def test_f_statement_never_calls_a_broken_seal_sealed(tmp_path):
    """An unsealing logged without a verified lock, or sealed files that fail the released
    commitment, mean the sealing can no longer be relied on: the statement says so in place of
    "remain sealed", and an audit whose sealed files fail is not called complete."""
    from oal.program import f_corpus, f_seal

    d = tmp_path / "f" / "eval"
    _f_run(d)
    s = rp.FStudy("")
    f_seal.write_lock(d, _contenders())
    f_seal.unseal(d, f_corpus.load_config(), command="baselines")
    (d / f_seal.LOCK_FILE).unlink()  # the log stays; no lock verifies it
    text = rp.note_text(s.not_scored(d)[0])
    assert "an unsealing is logged" in text and "no unsealing has occurred" not in text
    assert "can no longer be relied on" in text and "remain sealed" not in text
    assert "4321" not in text and "777" not in text
    (d / f_seal.UNSEAL_LOG).unlink()
    assert "remain sealed" in rp.note_text(s.not_scored(d)[0])
    sealed = d / f_seal.SEALED_FILE
    sealed.write_bytes(sealed.read_bytes().replace(b"4321", b"4322"))
    text = rp.note_text(s.not_scored(d)[0])
    assert "complete: the production corpus is frozen" not in text
    assert "recorded as complete, but the sealed files do not verify" in text
    assert "can no longer be relied on" in text and "remain sealed" not in text
    assert "4322" not in text


def test_f_reads_the_dry_run_and_keeps_the_scope_apart_from_the_decision(tmp_path):
    d = tmp_path / "f" / "eval"
    _f_run(d)
    s = rp.FStudy("")
    row = next(r for r in s._checks(d, s._freeze(d)) if r[0] == DRYRUN_TEXT)
    assert row[1] == "unverified"
    doc = {
        "passed": True,
        "checks": {"resumed_in_fresh_process": True, "losses_bit_identical": True},
    }
    doc["dataset"] = {"dataset_sha256": DATASET}
    # dryrun.json holds the dry run's JSON object alone; the old runner's trailing verdict
    # line makes it no JSON object, read as F reads its rental condition: a failure.
    (d / "dryrun.json").write_text(
        json.dumps(doc, indent=2) + "\nPASS - pipeline correctness only\n"
    )
    row = next(r for r in s._checks(d, s._freeze(d)) if r[0] == DRYRUN_TEXT)
    assert row[1] == "fail" and "not one JSON object" in row[3]
    (d / "dryrun.json").write_text(json.dumps(doc, indent=2) + "\n")
    row = next(r for r in s._checks(d, s._freeze(d)) if r[0] == DRYRUN_TEXT)
    assert row[1] == "pass"
    doc["dataset"] = {"dataset_sha256": "b" * 64}
    (d / "dryrun.json").write_text(json.dumps(doc))
    row = next(r for r in s._checks(d, s._freeze(d)) if r[0] == DRYRUN_TEXT)
    assert row[1] == "unverified" and "other rows" in row[3]
    doc |= {"dataset": {"dataset_sha256": DATASET}, "passed": False}
    (d / "dryrun.json").write_text(json.dumps(doc))
    row = next(r for r in s._checks(d, s._freeze(d)) if r[0] == DRYRUN_TEXT)
    assert row[1] == "fail"
    (claim,) = s.claims(d)
    assert claim.outcome == "no-go"
    assert claim.detail.startswith("4 checks: 2 pass, 1 failed, 1 unverified")
    assert "Scope of any pass: a pass permits" in claim.detail


# ---------------------------------------------------------------------------------- D


def test_d_shows_its_descriptive_intervals_and_a_figure_with_its_own_caption(tmp_path):
    """Section 5 registers descriptive 95% intervals: the pilot table carries them with units,
    the across-seed summary is published, and the training-curve figure has a caption true of
    it (no intervals), a legend of trainer seeds and round ticks."""
    from test_d_rl_program import make_pilot

    from oal.program import d_rl

    full = tmp_path / "eval"
    d_rl.analyze(make_pilot(full / "pilot"), resamples=200)
    s = rp.DStudy("")
    frags = s.tables(full)
    t1, runs, t2 = frags[0], frags[1], frags[-1]
    # Section 5 reports fallbacks, stale choices and invalid proposals per run.
    (choices,) = [f for f in frags if f.caption.startswith("Choice accounting")]
    assert "training" in choices.html and "evaluation" in choices.html
    assert "restart check (method)" in runs.html and "gradient updates" in runs.html
    assert "minus R* (pp)" in t1.html and "final minus initial (pp)" in t1.html
    assert re.search(r"[+-]\d+\.\d\d \[[+-]\d+\.\d\d, [+-]\d+\.\d\d\]", t1.html)
    assert "worst 5% mean" in t1.html and "5th percentile" in t1.html
    assert "percentage points" in t1.caption and "95%" in t1.caption
    assert "seed-averaged final minus R* (pp)" in t2.html and "SD across seeds" in t2.html
    (fig,) = s.figures(full)
    # The figure's own description first, then section 5's mandatory caption, as Table D1.
    assert fig.caption.startswith(d_rl.curve_caption()) and "no interval" in fig.caption
    assert d_rl.CAPTION in t1.caption and fig.caption.endswith(d_rl.CAPTION)
    assert "trainer seed 3101" in fig.html and "class=legend" in fig.html
    ticks = re.findall(r">([0-9.]+[kM]?)</text>", fig.html)
    assert {"0", "250k", "500k", "750k", "1M"} <= set(ticks)
    assert not any(re.fullmatch(r"\d+\.\d{3,}M", t) for t in ticks)
    assert "(6 3)" not in fig.html


# ---------------------------------------------------------------------------------- C


def _c_run(d: Path, **over) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval_rows.jsonl").write_text(json.dumps({"parent": 300000, "evidence": FIXTURE}) + "\n")
    reqs = {k: True for k, _ in rp.C_CONDITIONS}
    a = {
        "schema": "oal.program.c/1",
        "label": FIXTURE,
        "parents": 1024,
        "study_status": "scored",
        "policies": {"rstar_age": {"weighted_mean": 0.5, "uniform_mean": 0.5}},
        "contrasts": {"c1_full_minus_rule_weighted": {"estimate": 1.0, "lower": 0.5, "upper": 1.5}},
        "exclusion_rule": {"requirements": reqs, "unmet": []},
        "validity": {k: True for k, _ in rp.C_VALIDITY},
        "coverage": {"exact": True, "missing": 0, "unexpected": 0, "duplicated": 0},
        "hard_violations": 0,
        "per_seed": {
            "ranker_full_s2101": {"weighted_mean": 0.51, "minus_rule_points": 1.0, "parents": 1024},
            "ranker_full_spread": {"std": 0.001, "range": 0.002},
        },
        "headroom": {"oracle": 0.6, "information_optimal": 0.55, "parents": 1024},
        "verdict": "five-point gain not excluded",
        "eval_rows_sha256": rp.sha256_file(d / "eval_rows.jsonl"),
    }
    for k, v in over.items():
        a[k] = v
    (d / "analysis.json").write_text(json.dumps(a))


def test_c_publishes_every_condition_of_its_exclusion_rule_and_its_diagnostics(tmp_path):
    """Ruling D names the conditions an exclusion needs; the report shows each with its result
    and counts, so a failed condition is visible apart from the verdict word, and it publishes
    the per-seed results and the headroom its rule text promises."""
    d = tmp_path / "eval"
    _c_run(d)
    html = " ".join(f.html for f in rp.CStudy("").tables(d))
    for _, text in (*rp.C_CONDITIONS, *rp.C_VALIDITY):
        assert f">{text}</td><td>met</td>" in html, text
    assert "missing 0, unexpected 0, duplicated 0" in html
    assert "ranker_full_s2101" in html and "minus R*age (points)" in html
    assert "blind to actual load" in html
    reqs = {k: True for k, _ in rp.C_CONDITIONS} | {"no_msgs_valid": False}
    _c_run(d, exclusion_rule={"requirements": reqs, "unmet": ["no_msgs_valid"]}, validity={})
    frags = rp.CStudy("").tables(d)
    html = " ".join(f.html for f in frags)
    assert ">valid no-messages ablation (advertisement-invariant)</td><td>not met</td>" in html
    assert "<td>complete held-out matrix</td><td>not recorded</td>" in html
    assert any("Unmet conditions: no_msgs_valid" in f.caption for f in frags)


# ------------------------------------------------------------------ figures, tables, reading


def test_one_numbering_scheme_the_protocols_with_withheld_numbers_skipped():
    def frag(kind: str, cap: str) -> rp.Fragment:
        return rp.Fragment(
            kind, "<svg></svg>" if kind == "figure" else "<table></table>", cap, "simulated"
        )

    figs = [
        frag("figure", "Figure A1: paired differences against local-only."),
        frag("figure", "Figure A1: paired differences against static placement."),
        frag("figure", "Figure A3: distribution."),
        frag("figure", "An extra figure."),
    ]
    got = rp.number_fragments("a", "figure", figs, "Figure A2 is withheld.")
    assert [n for n, _ in got] == ["Figure A1a", "Figure A1b", "Figure A3", "Figure A4"]
    assert got[0][1] == "Paired differences against local-only."
    tabs = [frag("table", "Longest demonstrated gap."), frag("table", "Capacity.")]
    got = rp.number_fragments("b", "table", tabs, "Table B1 with every cell is in a file.")
    assert [n for n, _ in got] == ["Table B2", "Table B3"]


def test_the_report_uses_no_second_numbering_scheme(tmp_path):
    from test_program_report import _b_fixture

    _b_fixture(tmp_path, "dev", range(200000, 200003))
    html, _ = rp.build_report(tmp_path)
    assert not re.search(r"\b(?:Table|Figure) [A-F]\.\d", html)
    assert "Table B2." in html and "Figure B1." in html
    assert "Figure B1. Figure B1" not in _text(html)


def test_a_column_empty_in_every_row_is_dropped():
    html = rp._table(
        ("contrast", "estimate", "98.33%", "95%"), [["x", "+1.00", "", "[0, 2]"]], {1, 2, 3}
    )
    assert "98.33%" not in html and "95%" in html
    assert html.count("class=num") == 4  # the numeric columns keep their alignment
    html = rp._table(("a", "b"), [["", ""]])
    assert "<th scope=col>a</th>" in html and "<th scope=col>b</th>" not in html


def test_every_a_figure_has_a_legend_of_the_policies_it_draws(tmp_path):
    from oal.report.svg import legend_swatch

    d = tmp_path / "a" / "eval" / "analysis"
    d.mkdir(parents=True)
    pols = [{"name": n} for n in ("local_only", "static_split", "greedy_pull", "edf_pull")]
    (d / "summary.json").write_text(json.dumps({"policies": pols}))
    svg = (
        '<svg class="chart"><title>Figure A1: x</title><desc>Intervals are 95%.</desc>'
        '<g class="mark s3"><title>greedy_pull A1 2m: +1</title></g>'
        '<g class="mark s4"><title>edf_pull A1 2m: +2</title></g></svg>'
    )
    (d / "fig_a1_vs_local.svg").write_text(svg)
    (f,) = rp.AStudy("").figures(d.parent)
    legend = f.html.split("</ul>")[0]
    assert legend_swatch(2) in legend and "greedy_pull" in legend and "edf_pull" in legend
    assert "local_only" not in legend  # only the series drawn
    assert rp._with_desc(f).caption.endswith("Intervals are 95%.")


def test_the_on_time_panel_says_once_that_it_is_not_a_funnel_stage(tmp_path):
    """Figure A2's on-time panel: the figure's own description defines it, and the caption
    names the panel without repeating that definition."""
    d = tmp_path / "a" / "eval" / "analysis"
    d.mkdir(parents=True)
    pols = [{"name": n} for n in ("local_only", "greedy_pull")]
    funnel = {"nested_by_cut_end": True, "rows_checked": 9}
    (d / "summary.json").write_text(json.dumps({"policies": pols, "funnel_check": funnel}))
    desc = (
        "All on-time credit of J wherever and whenever computed. Not a funnel stage: it "
        "includes work done after the cut."
    )
    svg = (
        f'<svg class="chart"><title>Figure A2: on time</title><desc>{desc}</desc>'
        '<g class="mark s3"><title>greedy_pull: +1</title></g></svg>'
    )
    (d / "fig_a2_on_time.svg").write_text(svg)
    (f,) = [f for f in rp.AStudy("").figures(d.parent) if "on time" in f.html]
    cap = rp._with_desc(f).caption
    assert desc in cap
    assert cap.lower().count("not a funnel stage") == 1, cap
    assert cap.lower().count("wherever and whenever") == 1, cap


def _section(claims, tables=(), figures=()) -> rp.Section:
    st = rp.Status("complete", {}, "fixture")
    return rp.Section(
        "b",
        "t",
        "Which policy?",
        st,
        "eval",
        None,
        list(claims),
        list(tables),
        list(figures),
        "Limits.",
    )


def test_a_section_answers_first_then_defines_its_names_and_states_a_shared_rule_once():
    claims = [
        rp.Claim(
            f"Ranges: query_deadline, w{i}",
            "THE RULE",
            "no demonstrated range",
            "simulated",
            "complete",
            "why",
        )
        for i in range(5)
    ]
    claims.append(
        rp.Claim("Primary hypothesis", "THE AIM", "not observed", "simulated", "complete")
    )
    pair = [rp.Claim(f"Second: {x}", "TWICE", "n/a", "simulated", "complete") for x in "pq"]
    table = rp.Fragment("table", "<table><tr><td>x</td></tr></table>", "A table.", "simulated")
    html = rp.render_section(_section(claims + pair, [table]), 2)
    assert html.count("THE RULE") == 1 and html.count("no demonstrated range") == 5
    assert html.count("TWICE") == 1  # two decisions under one rule state it once
    order = [
        html.index(k)
        for k in (
            "Question",
            "decision rule and result",
            "THE AIM",  # the primary hypothesis answers before the per-curve decisions
            "THE RULE",
            "What it cannot establish",
            "Names used",
            "Table B1.",
        )
    ]
    assert order == sorted(order)
    assert "<dt>query_deadline</dt>" in html and "<dt>ranker_full</dt>" not in html


# ------------------------------------------------------------------ engineering measurements


def _step(name: str, threads: int = 5, **kw) -> dict:
    row = {"name": name, "exit": 0, "wall_s": 1.0, "threads": threads, "status": "done"}
    return row | {"attempts": [{"exit": 0}], "restarts": 0, "failures": []} | kw


def test_interrupted_launches_are_listed_from_the_step_records(tmp_path):
    """A start row that nothing closes and a row marked crashed are interrupted launches: the
    header counts them and the engineering section lists them, with what was measured."""
    rows = [
        _step("gates"),
        {"name": "e", "status": "started", "pid": 41, "started_utc": "2026-01-01T00:00:00Z"},
        {"name": "e", "status": "crashed", "pid": 41, "reason": "no end", "wall_s": 9.5},
        {"name": "e", "status": "started", "pid": 77, "started_utc": "2026-01-01T01:00:00Z"},
        _step("e", pid=77),
        {"name": "c", "status": "started", "pid": 88, "started_utc": "2026-01-01T02:00:00Z"},
    ]
    gone = rp.interrupted_launches(rows)
    assert [(r["name"], r["interruption"]) for r in gone] == [
        ("e", "crashed"),
        ("c", "no end recorded"),
    ]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = _text(rp.build_report(tmp_path)[0])
    head = _text(rp.build_report(tmp_path)[0].split("</header>")[0])
    assert (
        "Run integrity: Two held-out launches (E and C) were interrupted (crashed: E; no end "
        "recorded: C); 1 of them resumed; details under Engineering measurements." in head
    )
    assert "Interrupted launches Two held-out launches (E and C) were interrupted" in text
    assert "held-out step e, started 2026-01-01T00:00:00Z, pid 41: crashed: no end" in text
    assert "measured before it ended: 9.5 s wall" in text
    assert "step c, started 2026-01-01T02:00:00Z, pid 88: started, and no end" in text
    assert "run_all step e" in text and "run_all step c" not in text  # a start is no step row
    (tmp_path / "steps.jsonl").write_text(json.dumps(_step("gates")) + "\n")
    text = _text(rp.build_report(tmp_path)[0])
    assert "Interrupted launches none logged, and no unexplained resume" in text
    assert "Run integrity: No launch was interrupted." in text


def test_a_launch_crashed_before_its_first_heartbeat_is_reported_with_no_wall_time(tmp_path):
    """reconcile records a launch killed before its first heartbeat with wall time None; the
    report lists it as crashed, with its wall time not recorded, and skips the end row the
    killed launcher was writing (the cut last line)."""
    from oal.program import launch

    start = {"name": "e", "status": "started", "pid": 41, "launch_id": "x1"}
    start |= {"started_utc": "2026-01-01T00:00:00Z", "started_epoch": 1.0}
    crashed = launch.crashed_row(start, None, 100.0)
    assert crashed["wall_s"] is None and crashed["status"] == "crashed"
    rows = [_step("gates"), start, crashed]
    body = "".join(json.dumps(r) + "\n" for r in rows) + json.dumps(_step("c"))[:30]
    (tmp_path / "steps.jsonl").write_text(body)
    html, _ = rp.build_report(tmp_path)
    sec = html.split("<section id=engineering>")[1].split("</section>")[0]
    eng = _text(sec)
    row = re.search(r"<tr><td>run_all step e</td>(.*?)</tr>", sec)
    assert row, "the crashed launch has its own row"
    cells = [_text(c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row.group(1))]
    assert cells[0] == "not recorded"  # wall time
    assert "None" not in cells  # threads the crashed record never held are blank, not "None"
    assert "crashed (no exit recorded)" in cells and "run_all step c" not in eng
    assert "held-out step e, started 2026-01-01T00:00:00Z, pid 41: crashed" in eng


def test_engineering_rows_take_threads_from_the_records_carry_labels_and_follow_the_plan(tmp_path):
    runs = tmp_path
    plan = {"mode": "eval", "workers": 5, "order": ["a", "b", "f", "e", "c", "d"]}
    plan["experiments"] = {"a": {"threads": 5}, "c": {"threads": 5}, "d": {"threads": 6}}
    (runs / "plan.json").write_text(json.dumps(plan))
    rows = [_step("gates"), _step("a"), _step("d", threads=6), _step("c", threads=4)]
    (runs / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = runs / "a" / "eval" / "analysis"
    a.mkdir(parents=True)
    cost = {"worker_seconds_per_scored_row": 0.002, "label": "measured (this machine)"}
    (a / "summary.json").write_text(json.dumps({"cost": cost}))
    c = runs / "c" / "eval"
    _c_run(c)
    an = json.loads((c / "analysis.json").read_text())
    an["projection"] = {
        "cpu_s_per_episode": 0.001,
        "episode_runs_fixed": 10.0,
        "episode_runs_per_eval_parent": 32.0,
        "fixed_serial_s": 5.0,
    }
    an["timings_measured"] = {
        "threads": 4,
        "pair_rows": {"stage_wall_s": 0.3, "resumed": True, "process_wall_s": 0.0},
        "training": {"stage_wall_s": 9.0, "models": [{"resumed": True}, {"resumed": False}]},
    }
    (c / "analysis.json").write_text(json.dumps(an))
    html, _ = rp.build_report(runs)
    eng = _text(html.split("<section id=engineering>")[1].split("</section>")[0])
    assert (
        "Experiment A (held-out run) 2.00 ms worker time per scored row measured 5 threads" in eng
    )
    # A held-out run of the full allocation measured the full run's cost: no projection.
    assert an["parents"] == rp.C_PLANNED_PARENTS["eval"]
    assert "Experiment C (held-out run)" in eng and "measured 4 threads" in eng
    assert "projected to the full run" not in eng
    # A smaller held-out run is projected to the full allocation, and says so.
    small = dict(an, parents=64)
    (c / "analysis.json").write_text(json.dumps(small))
    eng_small = _text(rp.build_report(runs)[0].split("<section id=engineering>")[1])
    assert "projected 4 threads" in eng_small
    assert "measured on this held-out run, projected to the full run" in eng_small
    (c / "analysis.json").write_text(json.dumps(an))
    assert "? workers" not in eng and "6 workers" not in eng
    assert (
        eng.index("run_all step gates")
        < eng.index("run_all step a")
        < eng.index("run_all step c")
        < eng.index("run_all step d")
    )
    assert "reused from an earlier invocation (no process time recorded here)" in eng
    assert "1 of 2 models trained in this invocation, 1 reused" in eng
    prov = _text(html.split("<section id=provenance>")[1])
    assert "Thread cap 5 (plan); exceeded by D with 6 configured threads" in prov
    # A plan that states the sum of a study's pools is read by that sum (ruling G literally).
    plan["experiments"]["d"]["thread_total"] = 20
    (runs / "plan.json").write_text(json.dumps(plan))
    prov = _text(rp.build_report(runs)[0].split("<section id=provenance>")[1])
    assert "exceeded by D with 20 configured threads" in prov
    # C reused a model and a stage although no interrupted C launch is logged: said in the
    # engineering section and in the opening.
    unlogged = "No interrupted launch is logged, but C's held-out run resumed work from an "
    assert unlogged + "earlier unlogged launch (1 model reused, 1 stage reused)" in eng
    assert "Run integrity: " + unlogged in _text(html.split("</header>")[0])


def test_d_has_a_cost_row_for_its_held_out_pilot(tmp_path):
    from test_d_rl_program import make_pilot

    from oal.program import d_rl

    full = tmp_path / "eval"
    pilot = make_pilot(full / "pilot")
    for f in (pilot / "runs").glob("*/summary.json"):
        f.write_text(json.dumps(json.loads(f.read_text()) | {"cpu_s": 200.0}))
    d_rl.analyze(pilot, resamples=200)
    c = rp.DStudy("").cost(full)
    assert c and c["unit"] == "trainer decision" and c["label"] == "measured"
    assert c["seconds_per_unit"] == pytest.approx(200.0 / 1_000_037)


def test_figure_a3_has_no_tick_that_collides_with_its_origin():
    """A 0.05 quantile tick sat on top of the 0 tick at this width; the bottom 5% is a shaded
    band and the caption says so."""
    import numpy as np

    from oal.program import a_rules

    rng = np.random.default_rng(0)
    order = ["local_only", "static_split", "greedy_pull"]
    scores = {p: rng.uniform(size=50) for p in order}
    svg = a_rules.figure_a3(order, ["greedy_pull"], "local_only", scores, "eval")
    ticks = re.findall(r"<text[^>]*>([^<]*)</text>", svg)
    assert {"0", "0.25", "0.5", "0.75", "1"} <= set(ticks) and "0.05" not in ticks
    assert "shaded band is the bottom 5%" in svg and 'class="band"' in svg


def test_a_figure_keeps_readable_ticks_on_a_phone():
    """On a narrow screen a figure is scaled to its box, never scrolled with part of it hidden;
    its drawing is narrow enough that tick labels stay readable (the full check of every drawing
    is in test_report_figures)."""
    assert "figure svg{max-width:100%;height:auto}" in rp.EXTRA_CSS
    assert "min-width:480px" not in rp.EXTRA_CSS and "min-width:600px" not in rp.EXTRA_CSS


def test_running_text_in_a_table_keeps_a_readable_width_on_a_phone():
    why = "gap 0 does not pass (214/640 with lower bound 0.2683 < target 0.95)"
    html = rp._table(["policy", "n", "first failure"], [["trust", 640, why]], numeric=(1,))
    assert f"<td class=prose>{why}" in html.replace("&lt;", "<") and "<td>trust</td>" in html
    assert "td.prose{min-width:14em}" in rp.EXTRA_CSS


def test_a_long_digest_in_running_text_wraps_on_a_phone():
    """The F statement names its commitment and the C learner-lock digest (ruling 3): on a
    narrow screen a 64-character digest wraps inside the section instead of running past it."""
    assert "section p,section li,figcaption{overflow-wrap:break-word}" in rp.EXTRA_CSS


def test_print_is_light_and_scales_every_font_together():
    """Printed from a dark-scheme browser, the page keeps dark ink on white paper; and the
    print size is set on the root, so text sized in rem shrinks with the body text."""
    css = rp.EXTRA_CSS[rp.EXTRA_CSS.index("@media print") :]
    assert "color-scheme:light" in css and "--ink:#191919" in css and "--surface:#fff" in css
    assert "html,body{font-size:11px}" in css


def _f_section(state: str, sealed: str) -> rp.Section:
    return rp.Section(
        "f", "F", "", rp.Status(state, {}, "ok"), "eval", None, [], [], [], "", sealed=sealed
    )


def test_provenance_lists_the_raw_files_held_back_while_the_lock_is_pending(tmp_path):
    """The report says which raw files a releaser holds back: every F file that could rebuild a
    sealed value, C's F-derived detail and trained weights, while the lock is pending and after
    a verified unsealing alike; only the sentence before the list changes."""
    html, _ = rp.build_report(tmp_path / "program")
    prov = html[html.index("<section id=provenance>") :]
    prov = prov[: prov.index("</section>")]
    assert "<h3 id=holdback>Held back from release</h3>" in prov
    # A list, which wraps on a phone, not a table that scrolls sideways with its reasons cut.
    held = prov[prov.index("id=holdback") :]
    assert "<ul class=holdback>" in held and "<table" not in held
    pats = [p for p, _ in rp.HELD_BACK]
    for want in ("f/*/exports/**", "f/*/sealed/**", "f/*/model_lock.json", "f/*/scores/**"):
        assert want in pats
    for want in ("c/*/analysis.json", "c/*/learner_lock.json", "c/*/models/**", "d/**/*.pt"):
        assert want in pats
    for p in pats:
        assert f"<code>{p}</code>" in prov, p
    assert "joint model lock is pending" in _text(prov)
    pending = rp._release_section([_f_section("complete", "sealed until the model lock")])
    unsealed = rp._release_section([_f_section("complete", "")])
    assert "joint model lock is pending" in pending
    assert "joint model lock is pending" not in unsealed and "stay held back" in unsealed
    for p in pats:
        assert f"<code>{p}</code>" in pending and f"<code>{p}</code>" in unsealed


def test_tables_and_figures_are_shown_in_number_order():
    """A study may build its tables in any order; the page shows Table B2 before Table B3."""
    tab = [
        rp.Fragment(
            "table", f"<table><tr><td>{n}</td></tr></table>", f"Table B{n}: t{n}.", "simulated"
        )
        for n in (1, 3, 4, 2)
    ]
    fig = [
        rp.Fragment("figure", f"<svg><desc>f{n}</desc></svg>", f"Figure B{n}: f{n}.", "simulated")
        for n in (2, 1)
    ]
    sec = _section([], tab, fig)
    nums = [n for n, _, _ in rp.numbered_fragments(sec)]
    assert nums == ["Table B1", "Table B2", "Table B3", "Table B4", "Figure B1", "Figure B2"]
    page = rp.render_section(sec, 1)
    at = [page.index(f"<td>{n}</td>") for n in (1, 2, 3, 4)]
    assert at == sorted(at)


def test_every_parent_count_is_written_with_a_thousands_separator(tmp_path):
    """The opening's counts are written as the rest of the page writes them: '1,024'."""
    c1 = {"estimate": 1.5, "lower": 1.2, "upper": 1.8, "n": 1024}
    doc = {"schema": "oal.program.c/1", "contrasts": {"c1_full_minus_rule_weighted": c1}}
    doc["parents"] = 1024
    (tmp_path / "analysis.json").write_text(json.dumps(doc))
    assert "n = 1,024 parents" in rp.CStudy("").headline(tmp_path)
    table = rp.c_contrast_table(doc, "simulated", "complete")
    assert "1,024 of 1,024" in table.html
    assert rp._num(1024) == "1,024" and rp._num("?") == "?" and rp._num(True) == "True"
