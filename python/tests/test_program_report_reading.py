"""What a sceptical reader of the program evidence report needs to see (oal.program.report):
F's sealed values after the model lock, D's intervals, C's validity conditions, readable
figures and tables, labelled engineering measurements and interrupted launches. Every row and
number here is a synthetic test fixture; none is a result."""

from __future__ import annotations

import json
import re
from pathlib import Path

from oal.program import report as rp

FIXTURE = "synthetic test fixture, not a result"
DRYRUN_TEXT = "weighted 20 versus fresh-process 10+10 exact resume on the frozen rows (dryrun.json)"
DATASET = "a" * 64


def _text(html: str) -> str:
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", " ", html, flags=re.DOTALL)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


# ---------------------------------------------------------------------------------- F


def _f_run(d: Path, *, gate_value: int = 4321, baseline_rows: int = 777) -> dict:
    """A frozen production F run directory with a sealed document (fixture values)."""
    from oal.program import f_audit, f_seal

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
    }
    (d / "freeze.json").write_text(json.dumps(freeze))
    return freeze


def _contenders() -> dict:
    from oal.program import f_corpus, f_seal

    names = f_seal.planned_contenders(f_corpus.load_config())
    locked = {k: {"fixture": FIXTURE} for k in f_seal.LOCKED_FIELDS}
    out = {names[0]: {"status": "locked", "seeds": [1, 2, 3], **locked}}
    for n in names[1:]:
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
    (d / "dryrun.json").write_text(
        json.dumps(doc, indent=2) + "\nPASS - pipeline correctness only\n"
    )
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
    t1, t2 = s.tables(full)
    assert "minus R* (pp)" in t1.html and "final minus initial (pp)" in t1.html
    assert re.search(r"[+-]\d+\.\d\d \[[+-]\d+\.\d\d, [+-]\d+\.\d\d\]", t1.html)
    assert "worst 5% mean" in t1.html and "5th percentile" in t1.html
    assert "percentage points" in t1.caption and "95%" in t1.caption
    assert "seed-averaged final minus R* (pp)" in t2.html and "SD across seeds" in t2.html
    (fig,) = s.figures(full)
    assert "Intervals" not in fig.caption and "no interval" in fig.caption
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
        assert f"<td>{text}</td><td>met</td>" in html, text
    assert "missing 0, unexpected 0, duplicated 0" in html
    assert "ranker_full_s2101" in html and "minus R*age (points)" in html
    assert "information-optimal" in html
    reqs = {k: True for k, _ in rp.C_CONDITIONS} | {"no_msgs_valid": False}
    _c_run(d, exclusion_rule={"requirements": reqs, "unmet": ["no_msgs_valid"]}, validity={})
    frags = rp.CStudy("").tables(d)
    html = " ".join(f.html for f in frags)
    assert "<td>valid no-messages ablation (advertisement-invariant)</td><td>not met</td>" in html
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


def test_a_section_answers_first_defines_its_names_and_states_a_shared_rule_once():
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
    table = rp.Fragment("table", "<table><tr><td>x</td></tr></table>", "A table.", "simulated")
    html = rp.render_section(_section(claims, [table]), 2)
    assert html.count("THE RULE") == 1 and html.count("no demonstrated range") == 5
    order = [
        html.index(k)
        for k in (
            "Question",
            "Names used",
            "decision rule and result",
            "What it cannot establish",
            "Table B1.",
        )
    ]
    assert order == sorted(order)
    assert "<dt>query_deadline</dt>" in html and "<dt>ranker_full</dt>" not in html
