"""What an outside referee of the program evidence report asked for (oal.program.report): a run
on practice seeds never passes for the registered result, the opening says what was asked and
found, every statement matches the analysis it reads, and the binding conditions of the rulings
are shown. Every row and number here is a synthetic test fixture; none is a result."""

from __future__ import annotations

import html as htmllib
import json
import re
from pathlib import Path

import pytest
import test_program_report as tpr
from test_program_report import _a_analyse, _bind, _section

from oal.program import report as rp

a_eval_namespace = tpr.a_eval_namespace  # the shrunk A evaluation namespace fixture

FIXTURE = "synthetic test fixture, not a result"


def _text(html: str) -> str:
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", " ", html, flags=re.DOTALL)
    return htmllib.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))


def _rows(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ------------------------------------------------------------- practice seeds are not registered


def test_parents_outside_the_registered_namespace_are_named_with_their_range(tmp_path):
    from oal.program import seeds

    reg = seeds.load()
    ns = next(e for e in reg["namespace"] if e["name"] == "split_eval")
    d = tmp_path / "a" / "eval"
    inside = int(ns["start"])
    _rows(d / "rows.jsonl", [{"policy": "x", "seed": inside, "evidence": FIXTURE}])
    assert rp.seed_problem("a", d) is None
    outside = [int(ns["stop"]) + 7, int(ns["stop"]) + 9]
    _rows(
        d / "rows.jsonl",
        [{"policy": "x", "seed": s, "nested": {"seed": 1}, "evidence": FIXTURE} for s in outside],
    )
    why = rp.seed_problem("a", d)
    assert why and f"({outside[0]}–{outside[1]})" in why and "split_eval" in why
    assert f"({ns['start']}–{int(ns['stop']) - 1})" in why
    # A row whose key follows a nested object is parsed rather than matched inside the object.
    _rows(d / "rows.jsonl", [{"meta": {"seed": outside[0]}, "seed": inside}])
    assert rp.run_parents("a", d) == {inside}


def test_d_trainer_seeds_other_than_the_registered_ones_are_named(tmp_path):
    d = tmp_path / "d" / "eval"
    (d / "pilot").mkdir(parents=True)
    (d / "pilot" / "plan.json").write_text(json.dumps({"trainer_seeds": [91, 92, 93]}))
    why = rp.seed_problem("d", d)
    assert why and "trainer seeds 91, 92, 93 are not the registered 3101, 3102, 3103" in why


def test_a_complete_run_on_practice_seeds_carries_no_verdict_and_says_why(
    tmp_path, a_eval_namespace, monkeypatch
):
    """The registered A run gives its verdict; the same run read against a namespace its parents
    are not in is "not registered": no verdict, a banner at the top, the reason in the status
    line and the opening table, and the held-out label withheld."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    assert _section(runs, "a")[1].status.state == "complete"
    monkeypatch.setitem(rp.HELD_OUT_NAMESPACE, "a", "incident_eval")
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and rp.NOT_REGISTERED in a.status.qualifiers
    assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}
    text = _text(html)
    assert "Rehearsal on practice seeds: not a registered result" in text
    assert "outside the registered held-out namespace incident_eval" in text
    head = _text(html.split("</header>")[0])
    assert "No verdict: practice seeds, not a registered result" in head
    sec = _text(html.split("<section id='exp-a'")[1].split("</section>")[0])
    assert "practice seeds, not the registered held-out parents" in sec
    assert "held-out evaluation;" not in sec


def test_a_freeze_whose_seed_registry_is_not_the_registered_one_is_flagged(
    tmp_path, a_eval_namespace
):
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    fz = json.loads((runs / "freeze.json").read_text())
    (runs / "freeze.json").write_text(json.dumps(fz | {"seed_registry_sha256": "0" * 64}))
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and rp.NOT_REGISTERED in a.status.qualifiers
    assert "is not the registered experiments/program/seeds.toml" in _text(html)


# ------------------------------------------------------------------------------ the opening


def test_the_opening_states_what_was_asked_found_and_how_far_to_trust_it(
    tmp_path, a_eval_namespace
):
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    html, _ = rp.build_report(runs)
    head = _text(html.split("</header>")[0])
    for sentence in rp.LEDE:
        assert sentence in head
    assert "Findings at a glance" in head and rp.QUESTION_SHORT["a"] in head
    assert rp.LIMIT_SHORT["c"] in head
    # A's verdict, its headline estimate with interval and n, and the verdict in the contents.
    assert re.search(r"Supported: \S+", head)
    assert re.search(r"minus static placement: [+-]\d+\.\d\d points \[[+-]\d+\.\d\d, ", head)
    assert "Experiment A — Supported" in head and "Complete" not in head
    for term in ("parent", "split share", "point", "ample return", "R*", "gates G0 to G6"):
        assert f" {term} " in head, term
    # Hashes, fingerprint and machine move to a provenance block at the end.
    assert "Freeze manifest SHA-256" not in head
    prov = _text(html.split("<section id=provenance>")[1])
    assert "Freeze manifest SHA-256" in prov and "frozen; mode eval" in prov


# --------------------------------------------------------------------------------- Experiment A


def test_a_reading_names_the_failed_condition_and_the_second_question():
    s = {
        "policies": [
            {"spec": "local_only", "name": "local_only"},
            {"spec": "static_split", "name": "static_split"},
            {"spec": "g[x=1]", "name": "g"},
        ],
        "qualification": {
            "primary_hypothesis_supported": False,
            "qualifying": [],
            "checks": {"g[x=1]": {"lower_vs_local_pp": 2.0}},
        },
        "pairwise_adjusted": [
            {
                "policy": "static_split",
                "baseline": "g",
                "estimate_pp": -3.0,
                "lower_pp": -4.0,
                "upper_pp": -2.0,
                "parents": 40,
            },
        ],
        "verdict": "NO rule qualifies. Declared before opening: not underpowered.",
    }
    text = rp.a_reading(s)
    assert "The best rule, g, gains +3.00 points [+2.00, +4.00] over static placement" in text
    assert "n = 40); at least 5 were required" in text
    assert "All 1 adaptive rules beat local-only" in text
    assert "none qualified, so it does not arise" in text
    assert text.endswith("Declared before opening: not underpowered.")


# --------------------------------------------------------------------------------- Experiment B


def test_b_primary_reading_compares_each_comparator_and_gives_the_real_reason():
    regimes = [("light", "reserved"), ("heavy", "shared")]
    none = {(p, w, r): None for p in ("query_deadline", "trust", "query_first") for w, r in regimes}
    text = rp.b_primary_reading(none, regimes)
    assert text.startswith("Not observed: deadline-aware querying, trust and ordinary querying")
    assert "at gap 0 in all 2 fixed-deadline regimes" in text
    g = dict(none) | {("query_deadline", "light", "reserved"): 30.0}
    g |= {("query_first", "light", "reserved"): 30.0}
    text = rp.b_primary_reading(g, regimes)
    assert "longer than trust in: light/reserved" in text
    assert "longer than ordinary querying in: in no regime" in text


def test_b_design_notes_name_identical_relays_and_a_floor_set_by_the_deadline():
    cells = []
    for relay in ("reserved", "shared"):
        for gap, ok in ((0, 600), (120, 0)):
            cells.append(
                {
                    "policy": "trust",
                    "workload": "light",
                    "relay": relay,
                    "deadline_mode": "fixed",
                    "gap_minutes": str(gap),
                    "successes": str(ok),
                    "trials": "640",
                    "fail_service_floor": "640" if gap else "0",
                }
            )
    notes = " ".join(rp.b_design_notes(cells))
    assert "identical success counts in all 2 comparisons" in notes
    assert "At gaps of 120 minutes every policy fails" in notes
    assert "due 60 minutes after release" in notes
    cells[0]["successes"] = "599"
    assert "identical" not in " ".join(rp.b_design_notes(cells))


# --------------------------------------------------------------------------------- Experiment C


def _c_analysis() -> dict:
    con = {"estimate": 1.5, "lower": 1.2, "upper": 1.8, "n": 64}
    return {
        "policies": {
            "ranker_full": {"weighted_mean": 0.80},
            "rstar_age": {"weighted_mean": 0.78},
            "earliest_delivery": {"weighted_mean": 0.81},
            "local_only": {"weighted_mean": 0.70},
        },
        "rstar_age_frozen": "edf_pull_age[b=0.5]",
        "contrasts": {
            "c1_full_minus_rule_weighted": con,
            "c2_full_minus_no_fresh_weighted": con | {"estimate": 1.0},
        },
        "contrasts_equal_value": {
            "c1_full_minus_rule_weighted": {"estimate": 0.1, "lower": -0.1, "upper": 0.2},
            "c2_full_minus_no_fresh_weighted": {"estimate": 0.9, "lower": 0.5, "upper": 1.2},
        },
        "contrasts_uniform_cells": {"c1_full_minus_rule_uniform": con},
        "exclusion_rule": {"c1_reading": FIXTURE},
        "headroom": {"oracle": 0.81, "information_optimal": 0.805, "age_blind": 0.8049},
        "diagnostics": {
            "f_selection_by_cell": {"rstar_age": {"a": 0.25, "b": 0.75}},
            "first_action": {"rstar_age": {"offer:F": 1, "defer": 3}},
            "fallback_causes": {"ranker_full_s1": {"disagreement": 2}},
        },
        "calibration": {"full": {"1": {"ontime": {"brier": 0.125, "ece": 0.0625}}}},
    }


def test_c2_shows_the_sensitivities_beside_the_weighted_contrasts_and_says_if_they_agree():
    f = rp.c_contrast_table(_c_analysis(), "simulated", "complete")
    assert "equal job values (sensitivity)" in f.html and "uniform cell weights" in f.html
    assert "+0.10 [-0.10, +0.20]" in f.html and "+1.50 [+1.20, +1.80]" in f.html
    assert "agree on their side of zero for 1 of 2 contrasts" in f.caption
    assert "they differ for contrast 1" in f.caption and rp.WITHDRAWN_C in f.caption
    assert "are published" not in rp.DECISIONS["c"][0][1]


def test_c_ceilings_are_hindsight_and_the_reading_is_computed():
    a = _c_analysis()
    text = rp.c_headroom_reading(a)
    assert "Oracle minus R*age is 3.00 points, so no choice at the focal decision" in text
    assert "freshness is worth 0.01 points, less than contrast 2 (+1.00)" in text
    a["headroom"]["oracle"] = 0.90
    assert "no choice at the focal decision" not in rp.c_headroom_reading(a)


def test_c_baseline_note_names_a_simple_rule_as_high_as_the_ranker_and_r_star_age():
    note = rp.c_baseline_note(_c_analysis())
    assert "R*age is edf_pull_age[b=0.5], R* with an age penalty of 0.5 service times" in note
    assert "earliest_delivery (0.8100) scores as high as the full ranker (0.8000)" in note
    a = _c_analysis()
    a["policies"]["earliest_delivery"]["weighted_mean"] = 0.79
    assert "also scores above R*age (0.7800)" in rp.c_baseline_note(a)


def test_c_diagnostics_table_and_the_withdrawn_claims_are_shown(tmp_path):
    html, cap = rp.c_diagnostic_table(_c_analysis())
    assert "50.0% (25–75%)" in html and "defer 75%, offer:F 25%" in html
    assert "disagreement 2" in html and "0.1250 / 0.0625" in html
    assert "calibration.*.bins" in cap
    sec = rp.Section("c", "C", "Q?", rp.Status("not_run"), "none", None, [], [], [], "LIM")
    page = _text(rp.render_section(sec, 3))
    assert rp.WITHDRAWN_C in page and "Ruling D adds" in page
    assert "Conditions added before evaluation" in page and "(entry 86)" in page


# ------------------------------------------------------------------ conditions and quotation


def test_each_section_lists_its_added_conditions_and_quotes_the_registration():
    for letter in "abcdef":
        sec = rp.Section(
            letter, "T", "Report X.", rp.Status("not_run"), "none", None, [], [], [], ""
        )
        page = _text(rp.render_section(sec, 1))
        assert "Registered question and hypotheses, quoted from" in page
        for line in rp.CONDITIONS_ADDED[letter]:
            assert line in page
    a = _text(
        rp.render_section(
            rp.Section("a", "T", "Q", rp.Status("not_run"), "none", None, [], [], [], ""), 1
        )
    )
    assert "The return schedule is known exactly to every rule" in a


def test_d_methods_are_named_as_registered():
    terms = {t: d for _, t, d in rp.TERMS}
    for t in ("IPPO", "Independent Double DQN"):
        assert "one network shared by the three isolated nodes" in terms[t]
    assert "reset at every decision" in terms["Recurrent IPPO"]
    assert "less of it is usable at larger factors" in terms["E3"]


# ---------------------------------------------------------------------------- deviation log


def test_the_deviation_log_shows_archived_hashes_and_every_entry(tmp_path):
    from oal.program import freeze as fz

    entries = rp.deviation_entries()
    assert [int(e[0]) for e in entries] == list(range(1, len(entries) + 1))
    assert len(entries) >= 104
    page = _text(rp._deviation_section(rp.DeviationLog("P"), {"decision_record_sha256": None}))
    assert page.count("not archived with this freeze") == len(rp.DECISION_RECORDS)
    assert f"All {len(entries)} deviation entries" in page
    assert "archived with the freeze;" not in page
    rec = {r: fz._sha(fz.REPO / r) for r in rp.DECISION_RECORDS}
    page = _text(rp._deviation_section(rp.DeviationLog("P"), {"decision_records_sha256": rec}))
    assert page.count("matches the file at the report's commit") == len(rp.DECISION_RECORDS)
    assert rp._entry_experiments("§§4,7") == "C, F" and rp._entry_experiments("§§1–3") == "A, B"


def test_the_freeze_record_archives_the_decision_records():
    from oal.program import freeze as fz

    assert fz.DECISION_RECORDS == rp.DECISION_RECORDS
    rec = fz.build_record("dev", allow_dirty=True)
    assert set(rec["decision_records_sha256"]) == set(fz.DECISION_RECORDS)


# ------------------------------------------------------------------- engineering measurements


def test_a_wall_clock_cost_is_printed_as_wall_time_with_what_it_covers(tmp_path):
    from test_program_report_reading import _f_run

    d = tmp_path / "f" / "eval"
    fz = _f_run(d)
    (d / "freeze.json").write_text(json.dumps(fz | {"cost_measured": {"corpus_wall_s": 24.0}}))
    c = rp.FStudy("").cost(d)
    assert c["clock"] == "wall" and c["unit"] == "corpus build" and "dry run" in c["covers"]
    html, _ = rp.build_report(tmp_path)
    eng = _text(html.split("<section id=engineering>")[1])
    assert "24.0 s wall per corpus build" in eng and "CPU per corpus build" not in eng


def test_run_all_rows_show_tree_memory_and_sampled_threads_against_the_ceiling(tmp_path):
    step = {"name": "gates", "exit": 0, "wall_s": 1.0, "threads": 5, "status": "done"}
    step |= {"peak_rss_mib_process": 100.0, "peak_rss_mib_tree_sampled": 300.0}
    step |= {"peak_threads_sampled": 57, "attempts": [{"exit": 0}]}
    (tmp_path / "steps.jsonl").write_text(json.dumps(step) + "\n")
    plan = {"mode": "eval", "workers": 5, "thread_ceiling": 20, "experiments": {}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    html, _ = rp.build_report(tmp_path)
    eng = _text(html.split("<section id=engineering>")[1])
    assert "5 threads requested, sampled peak 57 threads, above the 20-thread ceiling" in eng
    assert "peak memory 300 MiB (whole process tree, sampled)" in eng
    prov = _text(html.split("<section id=provenance>")[1])
    assert "sampled peaks above the 20-thread ceiling" in prov and "gates 57" in prov


def test_the_run_plan_shows_measured_minutes_and_how_the_projection_fared(tmp_path):
    steps = [
        {"name": "a", "exit": 0, "wall_s": 120.0, "threads": 5, "status": "done"},
        {"name": "f", "exit": 0, "wall_s": 60.0, "threads": 5, "status": "done"},
    ]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps))
    plan = {"mode": "eval", "workers": 5, "order": ["a", "f"]}
    plan["experiments"] = {
        "a": {"threads": 5, "projected_minutes": 1.5},
        "f": {
            "threads": 5,
            "projected_minutes": 40.0,
            "unit": "corpus decision",
            "measured": {"cpu_s_per_unit": 2.0},
        },
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    html, _ = rp.build_report(tmp_path)
    eng = _text(html.split("<section id=engineering>")[1])
    assert "measured (min)" in eng and " 2.00 " in eng and " 1.00 " in eng
    assert "exceeded the projection, despite its 20% headroom, for A (2.00 against 1.50)" in eng
    assert "F took 2% of its projection" in eng and "not a cost estimate" in eng


@pytest.mark.parametrize("letter", list("abcdef"))
def test_every_short_question_and_limit_exists(letter):
    assert rp.QUESTION_SHORT[letter] and rp.LIMIT_SHORT[letter]
