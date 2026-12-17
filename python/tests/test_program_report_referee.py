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
    assert "the run's seed registry's SHA-256 is 0000000000000000, not the reviewed" in (
        _text(html)
    )


def test_a_freeze_that_records_no_seed_registry_is_not_registered(tmp_path, a_eval_namespace):
    """A freeze record without the registry's hash is a problem, never a pass: the checkout's
    registry is not taken in its place."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    fz = json.loads((runs / "freeze.json").read_text())
    del fz["seed_registry_sha256"]
    (runs / "freeze.json").write_text(json.dumps(fz))
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and rp.NOT_REGISTERED in a.status.qualifiers
    assert "the freeze record holds no seed registry hash" in _text(html)
    assert "Rehearsal on practice seeds: not a registered result" in _text(html)


def test_an_edited_registry_that_the_run_and_the_checkout_share_is_not_registered(
    tmp_path, a_eval_namespace, monkeypatch
):
    """The report compares the run's registry and the checkout's with the reviewed pin, never
    with each other: a rehearsal registry the freeze recorded and the checkout holds agrees with
    itself and is still refused (seeds.record_pin_problem)."""
    from oal.program import seeds

    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    edited = tmp_path / "seeds.toml"
    edited.write_text(seeds.REGISTRY.read_text() + "# a rehearsal edit\n")
    monkeypatch.setattr(seeds, "REGISTRY", edited)
    fz = json.loads((runs / "freeze.json").read_text())
    held = {"seed_registry_sha256": seeds.sha256(edited)}
    (runs / "freeze.json").write_text(json.dumps(fz | held))
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and rp.NOT_REGISTERED in a.status.qualifiers
    text = _text(html)
    print("XXX", text[text.find("registry") - 300 : text.find("registry") + 600])
    assert "the run's seed registry's SHA-256" in text
    assert "the checkout's seed registry's SHA-256" in text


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


_BRACKETS = {"(": ")", "[": "]"}


def _balanced(text: str) -> bool:
    stack = []
    for ch in text:
        if ch in _BRACKETS:
            stack.append(_BRACKETS[ch])
        elif ch in _BRACKETS.values() and (not stack or stack.pop() != ch):
            return False
    return not stack


def _opening_section(letter, claims=(), verdict="", state="complete") -> rp.Section:
    return rp.Section(
        letter,
        "T",
        "Q",
        rp.Status(state, {}, "r"),
        "eval",
        None,
        list(claims),
        [],
        [],
        "",
        verdict=verdict,
    )


def test_opening_verdicts_are_short_balanced_and_never_cut_from_a_sentence():
    """A verdict in the opening is written for it: at most 60 characters, brackets balanced,
    and never the first piece of a longer reason split at a semicolon."""
    long_reason = (
        "None of the 16 development runs (2 arms × 8 parents) met the convergence rule at cycles "
        "22–24: the charge and temperature criteria failed in every one (criteria per arm in "
        "Table E4; per parent in Table E4b)."
    )
    na = rp.Claim("Primary", "rule", rp.NOT_AVAILABLE, "simulated", "complete", long_reason)
    long_ok = rp.Claim("Primary", "rule", "x" * 80, "simulated", "complete", "")
    cases = [
        _opening_section("e", [na]),
        _opening_section("e", [na], verdict="No verdict: no arm met the convergence rule"),
        _opening_section("a", [long_ok]),
        _opening_section("b", state="development"),
    ]
    for sec in cases:
        v = rp._verdict(sec)
        assert len(v) <= rp.VERDICT_MAX and _balanced(v), v
        assert "None of the 16" not in v and "Table E4" not in v
    assert rp._verdict(cases[1]) == "No verdict: no arm met the convergence rule"
    a = {"convergence_criteria": {"E1-nominal-1.00": {"converged": 0}}, "periodic": {}}
    e = rp.EStudy("")
    e._analysis = lambda _d: a  # type: ignore[method-assign]
    assert e.short_verdict(Path("unused")) == "No verdict: no arm met the convergence rule"


def test_every_opening_verdict_of_a_rendered_report_is_short_and_balanced(
    tmp_path, a_eval_namespace
):
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    html, sections = rp.build_report(runs)
    head = html.split("</header>")[0]
    for sec in sections:
        v = rp._verdict(sec)
        assert len(v) <= rp.VERDICT_MAX and _balanced(v), (sec.letter, v)
    cells = re.findall(r"<td class=prose><strong>(.*?)</strong></td>", head)
    assert len(cells) == 6 and all(len(htmllib.unescape(c)) <= rp.VERDICT_MAX for c in cells)
    # On a phone the verdict is the second column, right after the experiment's letter.
    assert "<th scope=col>exp</th><th scope=col>verdict</th><th scope=col>question</th>" in head
    # The decision-record hash table scrolls inside its own wrapper instead of widening the page.
    dev = html.split("<section id=deviations")[1].split("</section>")[0]
    assert re.search(r"<div class=table-wrap><table><thead><tr><th scope=col>decision record", dev)


def _b_cell(policy, workload, relay, gap, successes, mode="fixed"):
    return {
        "policy": policy,
        "workload": workload,
        "relay": relay,
        "deadline_mode": mode,
        "gap_minutes": str(gap),
        "successes": str(successes),
        "trials": "640",
    }


def test_b_opening_states_the_hypothesis_and_answers_in_minutes_with_relays_counted_once():
    ranges, cells = [], []
    for pol in ("query_deadline", "trust", "query_first", "retry_immediately"):
        for wl in ("light", "heavy"):
            for rel in ("reserved", "shared"):
                gap = 30.0 if (pol, wl) == ("retry_immediately", "light") else None
                ranges.append(
                    {
                        "policy": pol,
                        "workload": wl,
                        "relay": rel,
                        "deadline_mode": "fixed",
                        "longest_demonstrated_gap_min": gap,
                    }
                )
                for g in (0, 10, 30, 60):
                    ok = 640 if gap is not None and g <= gap else 100
                    cells.append(_b_cell(pol, wl, rel, g, ok))
    head = rp.b_headline(ranges, cells, 640)
    assert head == (
        "Fixed deadlines, 95% target, 640 parents per cell (simulated): immediate retry holds 0 "
        "to 30 minutes under the light workload (reserved and shared relays, identical "
        "fixed-deadline counts), and fails even at gap 0 under the heavy workload (reserved and "
        "shared relays, identical fixed-deadline counts); deadline-aware querying, trust and "
        "ordinary querying fail even at gap 0 in every regime."
    )
    assert "2 of 4" not in head
    assert "Hypothesis: deadline-aware querying keeps a longer range" in rp.QUESTION_SHORT["b"]
    # Relays that share a range but not their counts are merged without the identical claim;
    # relays with different ranges are listed apart.
    cells = [
        c if c["relay"] == "reserved" or c["gap_minutes"] != "60" else {**c, "successes": "101"}
        for c in cells
    ]
    head = rp.b_headline(ranges, cells, 640)
    assert "under the light workload (reserved and shared relays)" in head
    ranges = [
        r
        if (r["policy"], r["workload"], r["relay"]) != ("retry_immediately", "light", "shared")
        else {**r, "longest_demonstrated_gap_min": 10.0}
        for r in ranges
    ]
    head = rp.b_headline(ranges, cells, 640)
    assert (
        "holds 0 to 30 minutes under the light workload (reserved relay), and holds 0 to 10 "
        in head
    )


def test_d_opening_headline_reports_the_budget_and_the_final_distance_from_r_star(tmp_path):
    from test_d_rl_program import make_pilot

    from oal.program import d_rl

    full = tmp_path / "eval"
    d_rl.analyze(make_pilot(full / "pilot"), resamples=200)
    rep = json.loads((full / "pilot" / "report" / "report.json").read_text())
    head = rp.DStudy("").headline(full)
    final = [r["minus_rstar_pp"] for r in rep["evaluation"] if r.get("checkpoint") == "final"]
    reached = sum(r["decisions"] >= r["budget"] for r in rep["runs"])
    assert head.startswith(f"{reached} of {len(rep['runs'])} training runs reached ")
    assert f"{min(final):+.2f} to {max(final):+.2f} points" in head
    assert head.endswith("(pilot, descriptive, no ranking).")


def test_e_opening_headline_is_the_exploratory_estimate_labelled_as_no_verdict():
    a = {
        "convergence_criteria": {"E1-nominal-1.00": {"converged": 0}},
        "periodic": {"storage_125_vs_100": {"status": "ineligible"}},
        "unconditional": {
            "storage_125_vs_100": {"estimate": 0.5, "nominal": [-0.25, 1.25], "parents": 64}
        },
    }
    e = rp.EStudy("")
    e._analysis = lambda _d: a  # type: ignore[method-assign]
    head = e.headline(Path("unused"))
    assert head == (
        "Exploratory, E1 after 24 scripted cycles (no arm met the convergence rule): battery "
        "125% minus 100%, nominal cooling, +0.50 points [-0.25, +1.25] (95%, descriptive), "
        "n = 64 parents. Not a verdict."
    )


def test_f_opening_says_the_corpus_passed_and_names_the_rental_checks_not_attempted(tmp_path):
    from test_program_report_reading import _f_run

    d = tmp_path / "f" / "eval"
    _f_run(d)
    s = rp.FStudy("")
    assert s.short_verdict(d) == "No-go: corpus passed, 2 rental checks not attempted"
    assert len(s.short_verdict(d)) <= rp.VERDICT_MAX
    assert s.headline(d) == (
        "Corpus and pipeline: all 2 checks pass. Rental preparation: 0 of 2 checks pass. Not "
        "attempted on this CPU host (2): exact-resume dry run; a fresh price quote. Each check "
        "not passed is a no-go under G6. Gate G6 checks the software only, so its pass is not "
        "rental readiness."
    )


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
    assert text.startswith("Deadline-aware querying, trust and ordinary querying all fail")
    assert "at gap 0 in all 2 fixed-deadline regimes" in text
    g = dict(none) | {("query_deadline", "light", "reserved"): 30.0}
    g |= {("query_first", "light", "reserved"): 30.0}
    text = rp.b_primary_reading(g, regimes)
    assert "longer than trust in: light/reserved" in text
    assert "longer than ordinary querying in: in no regime" in text
    assert "The verdict requires both in one regime" in text
    # The verdict: longer than trust in one regime and than ordinary querying in another is
    # not the primary hypothesis; longer than both in one regime is.
    assert rp.b_primary_regimes(g, regimes) == []
    split = dict(none) | {
        ("query_deadline", "light", "reserved"): 30.0,
        ("query_first", "light", "reserved"): 60.0,
        ("query_deadline", "heavy", "shared"): 10.0,
        ("trust", "heavy", "shared"): 10.0,
    }
    assert rp.b_primary_regimes(split, regimes) == []
    text = rp.b_primary_reading(split, regimes)
    assert "longer than trust in: light/reserved" in text
    assert "longer than ordinary querying in: heavy/shared" in text
    both = dict(split) | {("query_first", "light", "reserved"): 10.0}
    assert rp.b_primary_regimes(both, regimes) == ["light/reserved"]


def test_b_states_its_four_regimes_the_empty_prefix_convention_and_immediate_retry():
    """Entry 128 as accepted: the reading names the four fixed-deadline regimes the rule uses,
    shows both comparisons and immediate retry in each, and discloses that an empty prefix
    ranks below zero alone, described as coverage of zero versus no demonstrated range with no
    positive blackout duration; a regime that convention decides says so in the result."""
    regimes = sorted({(w, r) for w in ("light", "heavy") for r in ("reserved", "shared")})
    g = {
        (p, w, r): None
        for p in ("query_deadline", "trust", "query_first", "retry_immediately")
        for w, r in regimes
    }
    g |= {
        ("query_deadline", "light", "reserved"): 0.0,
        ("retry_immediately", "light", "reserved"): 10.0,
        ("query_deadline", "heavy", "shared"): 30.0,
        ("trust", "heavy", "shared"): 10.0,
        ("query_first", "heavy", "shared"): 60.0,
    }
    text = rp.b_primary_reading(g, regimes)
    assert (
        "The rule uses the 4 fixed-deadline regimes (workload/relay) heavy/reserved, "
        "heavy/shared, light/reserved, light/shared." in text
    )
    # Both comparisons and immediate retry in each regime, as a table beside the result.
    table = rp.b_regime_table(g, regimes)
    zero = "yes (coverage of zero versus no demonstrated range)"
    assert _body_rows(table)["light/reserved"] == [
        "0 minutes only",
        "no demonstrated range",
        "no demonstrated range",
        "0 to 10 minutes",
        zero,
        zero,
    ]
    assert _body_rows(table)["heavy/shared"] == [
        "0 to 30 minutes",
        "0 to 10 minutes",
        "0 to 60 minutes",
        "no demonstrated range",
        "yes",
        "no",
    ]
    assert rp.b_convention_text() in text
    assert "ranks below any policy with one, including a range of 0 minutes only" in text
    assert "no positive blackout duration" in text
    assert "Differing endpoints alone do not establish superiority" in text
    assert rp.b_primary_outcome(g, regimes) == (
        "longer demonstrated range in light/reserved (coverage of zero versus no demonstrated "
        "range)"
    )
    g[("query_first", "heavy", "shared")] = 20.0
    assert rp.b_primary_outcome(g, regimes).endswith(
        ", light/reserved (coverage of zero versus no demonstrated range)"
    )
    assert "heavy/shared" in rp.b_primary_outcome(g, regimes)
    none = {k: None for k in g}
    assert rp.b_primary_outcome(none, regimes) == "not observed"
    assert "Immediate retry has a demonstrated range in 0 of 4 regimes." in rp.b_primary_reading(
        none, regimes
    )


def _body_rows(table: str) -> dict[str, list[str]]:
    """A table's body rows by their first cell."""
    out = {}
    for tr in re.findall(r"<tr>(.*?)</tr>", table.split("<tbody>", 1)[1]):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr)
        out[cells[0]] = cells[1:]
    return out


def test_b_marks_every_result_the_empty_prefix_convention_decides():
    """A range against no demonstrated range is marked wherever it decides a result, not only
    coverage of zero, and the convention is stated only where it decides one (its citation is
    tested in test_program_report_second_reading)."""
    regimes = [("heavy", "shared"), ("light", "reserved")]
    g = {
        (p, w, r): None
        for p in ("query_deadline", "trust", "query_first", "retry_immediately")
        for w, r in regimes
    }
    g |= {("query_deadline", "heavy", "shared"): 10.0, ("query_first", "heavy", "shared"): 5.0}
    mark = "against no demonstrated range: no numerical difference"
    assert rp.b_primary_outcome(g, regimes) == f"longer demonstrated range in heavy/shared ({mark})"
    row = _body_rows(rp.b_regime_table(g, regimes))["heavy/shared"]
    assert row[1:3] == ["no demonstrated range", "0 to 5 minutes"]
    assert row[4:] == [f"yes ({mark})", "yes"]  # a real range: no mark
    assert rp.b_convention_text() in rp.b_primary_reading(g, regimes)
    g[("trust", "heavy", "shared")] = 2.0
    assert rp.b_primary_outcome(g, regimes) == "longer demonstrated range in heavy/shared"
    # Decided by no comparison: the convention is not stated.
    assert rp.B_CONVENTION_LEAD not in rp.b_primary_reading(g, regimes)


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
        "parents": 64,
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
    # How to read the table is body text beside it, not its caption (captions say what is shown).
    reading = rp.c_contrast_reading(_c_analysis())
    assert "agree on their side of zero for 1 of 2 valid contrasts" in reading
    assert "they differ for contrast 1" in reading and ("Contrast 1: " + FIXTURE + ".") in reading
    assert reading.endswith(
        "Contrast 1 keeps its sign but shrinks from +1.50 to +0.10 points at equal job values; "
        "its size reflects the focal job's 25% value (the declared stress treatment), not "
        "ordinary equal-value service."
    )
    assert "agree on their side" not in f.caption and "Contrast 1:" not in f.caption
    study = rp.CStudy("")
    study._analysis = lambda _d: _c_analysis()  # type: ignore[method-assign]
    assert study.tables(Path("unused"))[1].notes == (reading,)  # right below Table C2
    # The withdrawal is stated once, in the section, never again in a caption.
    assert rp.WITHDRAWN_C not in f.caption and "Withdrawn" not in f.caption
    assert "are published" not in rp.DECISIONS["c"][0][1]
    assert "64 of 64" in f.html and "void" not in f.caption


def _c_registered(d: Path) -> None:
    """Move a _c_run fixture's row onto the first registered held-out judgment parent."""
    from oal.program import seeds

    ns = next(e for e in seeds.load()["namespace"] if e["name"] == "judgment_eval")
    (d / "eval_rows.jsonl").write_text(json.dumps({"parent": int(ns["start"])}) + "\n")
    a = json.loads((d / "analysis.json").read_text())
    a["eval_rows_sha256"] = rp.sha256_file(d / "eval_rows.jsonl")
    (d / "analysis.json").write_text(json.dumps(a))


def test_c_decision_line_gives_estimate_interval_n_and_the_withdrawal_once(tmp_path):
    """The result of C's decision reads as the estimate with its 99% interval and n and where the
    upper end lies against +5; the withdrawal of the affirmative claims appears once."""
    a = _c_analysis()
    a["contrasts"]["c1_full_minus_rule_weighted"] = {
        "estimate": 1.5,
        "lower": 1.2,
        "upper": 1.8,
        "n": 64,
    }
    assert rp.c_decision_line(a) == (
        "Full ranker minus R*age +1.50 [+1.20, +1.80] points, 99%, n = 64; the upper end is "
        "below +5."
    )
    a["contrasts"]["c1_full_minus_rule_weighted"]["upper"] = 5.2
    assert rp.c_decision_line(a).endswith("the upper end is not below +5.")
    a["contrasts"]["c1_full_minus_rule_weighted"]["n"] = 63
    assert "is void (computed on 63 of 64 registered parents)" in rp.c_decision_line(a)
    from test_program_report_reading import _c_run

    runs = tmp_path / "program"
    d = _bind(runs, "c")
    c1 = {"estimate": 1.0, "lower": 0.5, "upper": 1.5, "n": 1024}
    _c_run(d, verdict="five-point gain excluded", contrasts={"c1_full_minus_rule_weighted": c1})
    _c_registered(d)
    html, c = _section(runs, "c")
    assert c.status.state == "complete", c.status
    (claim,) = c.claims
    assert claim.detail == (
        "Full ranker minus R*age +1.00 [+0.50, +1.50] points, 99%, n = 1,024; the upper end is "
        "below +5."
    )
    sec = _text(html.split("<section id='exp-c'")[1].split("</section>")[0])
    assert sec.count(rp.WITHDRAWN_C) == 1
    assert "Result: five-point gain excluded — Full ranker minus R*age +1.00" in sec


def test_c2_a_void_contrast_is_published_with_its_reasons_and_never_read():
    """Ruling D: a void contrast keeps its row, with the reasons, but takes no part in the
    agreement sentence, contrast 1's reading, the headline or the headroom comparison."""
    a = _c_analysis()
    a["exclusion_rule"] = {
        "c1_reading": "upper endpoint +1.80 points is strictly below +5",
        "void": {"c1_full_minus_rule_weighted": False, "c2_full_minus_no_fresh_weighted": True},
        "void_reasons": {"c2_full_minus_no_fresh_weighted": ["ablation changed a forbidden input"]},
    }
    f = rp.c_contrast_table(a, "simulated", "complete")
    assert "yes: ablation changed a forbidden input" in f.html
    reading = rp.c_contrast_reading(a)
    assert "for 0 of 1 valid contrasts; they differ for contrast 1" in reading
    assert "Void and not read: contrast 2" in f.caption
    assert "Contrast 1: upper endpoint +1.80" in reading
    assert "less than contrast 2" not in rp.c_headroom_reading(a)
    # Contrast 1 on fewer parents than registered: void even if the analysis says nothing.
    a["contrasts"]["c1_full_minus_rule_weighted"] = {
        "estimate": 1.5,
        "lower": 1.2,
        "upper": 1.8,
        "n": 63,
    }
    f = rp.c_contrast_table(a, "simulated", "complete")
    reading = rp.c_contrast_reading(a)
    assert "Contrast 1: void (computed on 63 of 64 registered parents; n = 63)" in reading
    assert "upper endpoint" not in reading and "63 of 64" in f.html
    d = Path("unused")
    study = rp.CStudy("")
    study._analysis = lambda _d: a  # type: ignore[method-assign]
    head = study.headline(d)
    assert (
        head.startswith("Full ranker minus R*age: void (computed on 63 of 64") and "[" not in head
    )


def test_c_ceilings_are_hindsight_and_the_reading_is_computed():
    """Entry 114: the headroom table is descriptive and in-sample and bounds no contrast. The
    caption states the oracle's margin over R*age on these parents and nothing more: no bound on
    what a choice or a policy could show, no population claim."""
    a = _c_analysis()
    a["headroom"]["parents"] = 64
    text = rp.c_headroom_reading(a)
    assert text == (
        "In these 64 parents the best hindsight choice averages 3.00 points above R*age. This is "
        "descriptive and in-sample, and bounds no contrast (entry 114)."
    )
    for withdrawn in (
        "falls short",
        "could reach",
        "could have",
        "population",
        "less than contrast",
    ):
        assert withdrawn not in text, withdrawn
    frags = rp.c_diagnostics(a, "simulated", "complete")
    (c5,) = [f for f in frags if "Hindsight ceilings" in f.caption]
    assert "No policy working from the local record" not in c5.caption
    assert c5.caption.endswith("bounds no contrast (entry 114).")
    a["headroom"].pop("oracle")
    assert rp.c_headroom_reading(a) == ""


def test_c_baseline_note_names_a_simple_rule_as_high_as_the_ranker_and_r_star_age():
    note = rp.c_baseline_note(_c_analysis())
    assert "R*age is edf_pull_age[b=0.5], R* with an age penalty of 0.5 service times" in note
    assert "earliest_delivery (0.8100) scores as high as the full ranker (0.8000)" in note
    a = _c_analysis()
    a["policies"]["earliest_delivery"]["weighted_mean"] = 0.79
    assert "also scores above R*age (0.7800)" in rp.c_baseline_note(a)


def c_judgment_withheld() -> str:
    from oal.program import c_judgment

    return c_judgment.withheld_text()


def test_c_diagnostics_table_and_the_withdrawn_claims_are_shown(tmp_path):
    html, cap = rp.c_diagnostic_table(_c_analysis())
    assert "50.0% (25–75%)" in html and "later 75%, offer to node F 25%" in html
    assert "disagreement 2" in html and "0.1250 / 0.0625" in html
    assert "calibration.*.bins" not in cap
    # The raw analysis is named only as a held-back file.
    assert cap.count("analysis.json") == 1
    assert "c/eval/analysis.json (see Held back from release)" in cap
    # F's corpus: the protected detail is deferred, named under "Held back from release".
    assert c_judgment_withheld() not in cap and "Held back from release" in cap
    assert "c/eval/analysis.json" in rp.c_release_text(_c_analysis())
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
        # The registration followed development runs (its preamble says so) and preceded the
        # registered evaluation; tests had used registered seeds before it (entry 185).
        assert "(written before any registered evaluation; its instructions" in page
        assert "before any run" not in page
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
    assert page.count("not archived with this freeze") == len(rp.BOUND_RECORDS) == 4
    assert "binds no digest of the registration and its decision records" in page
    assert f"All {len(entries)} deviation entries" in page
    assert "archived with the freeze;" not in page
    rec = fz.decision_records(fz.REPO)
    bound = {
        "decision_records_sha256": rec,
        "decision_record_sha256": fz.decision_record_digest(rec),
    }
    page = _text(rp._deviation_section(rp.DeviationLog("P"), bound))
    assert page.count("matches the file at the report's commit") == len(rp.BOUND_RECORDS)
    assert "docs/preregistration.md" in page and rec["docs/preregistration.md"] in page
    assert (
        "binds the registration and its 3 decision records by one digest inside its "
        f"fingerprint: decision_record_sha256 {bound['decision_record_sha256']}"
    ) in page
    # A digest that does not cover the archived hashes is never read as a binding.
    forged = {**bound, "decision_record_sha256": "f" * 64}
    page = _text(rp._deviation_section(rp.DeviationLog("P"), forged))
    assert "does not match the file hashes it archived: it is not read as a binding" in page
    # An edited record is shown as differing.
    changed = {**rec, "docs/amendments.md": "0" * 64}
    page = _text(rp._deviation_section(rp.DeviationLog("P"), {"decision_records_sha256": changed}))
    assert "but the file at the report's commit differs" in page
    assert rp._entry_experiments("§§4,7") == "C, F" and rp._entry_experiments("§§1–3") == "A, B"
    # A subsection number is not a section: §1.3 is not section 3 (experiment B).
    assert rp._entry_experiments("§§1.3,5") == "D" and rp._entry_experiments("§1.3") == "all"
    assert rp._entry_experiments("§§1.2–8") == "A, B, C, D, E, F"


def test_the_freeze_record_archives_the_decision_records():
    from oal.program import freeze as fz

    assert fz.DECISION_RECORDS == rp.DECISION_RECORDS
    rec = fz.build_record("dev", allow_dirty=True)
    assert set(rec["decision_records_sha256"]) == set(fz.BOUND_RECORDS)
    assert rec["decision_record_sha256"] == fz.decision_record_digest(
        rec["decision_records_sha256"]
    )
    assert rec["decision_record_sha256"] is not None


# ------------------------------------------------------------------- engineering measurements


def test_f_cost_is_printed_as_worker_time_per_planned_decision_with_what_it_covers(tmp_path):
    """F's cost is wall time times worker processes over the tier's planned decisions, plus the
    dry run as a fixed serial part: the table names that clock and unit, never CPU."""
    from test_program_report_reading import _f_run

    d = tmp_path / "f" / "eval"
    fz = _f_run(d)
    quotas = {"a": 100, "b": 140}
    cost = {"corpus_wall_s": 24.0, "audit_wall_s": 6.0, "audit_jobs": 2}
    (d / "freeze.json").write_text(json.dumps(fz | {"cost_measured": cost, "tier_quotas": quotas}))
    (d / "run.json").write_text(json.dumps({"jobs": 4, "tier_quotas": quotas}))
    (d / "wall.json").write_text(json.dumps({"dryrun_s": 30.0}))
    c = rp.FStudy("").cost(d)
    assert c["clock"] == "worker" and c["unit"] == "planned corpus decision"
    assert c["seconds_per_unit"] == pytest.approx((24.0 * 4 + 6.0 * 2) / 240)
    assert "dry run" in c["covers"] and "240 decisions" in c["covers"]
    html, _ = rp.build_report(tmp_path)
    eng = _text(html.split("<section id=engineering>")[1])
    assert "450.00 ms worker time per planned corpus decision" in eng
    assert "CPU per planned corpus decision" not in eng
    assert "plus 30.0 s fixed serial wall per run" in eng


def test_a_cost_is_printed_as_worker_time_per_scored_row_never_cpu(tmp_path):
    """A's cost per scored row is wall time times the sweep's workers (a_rules), not process CPU
    time: both the held-out and the development row name worker time."""
    for split in ("eval", "dev"):
        d = tmp_path / "a" / split / "analysis"
        d.mkdir(parents=True)
        cost = {"worker_seconds_per_scored_row": 0.004, "workers": 6, "label": "measured"}
        (d / "summary.json").write_text(json.dumps({"cost": cost}))
    assert rp.AStudy("").cost(tmp_path / "a" / "eval")["clock"] == "worker"
    eng = _text(rp._engineering([], {}, tmp_path))
    assert eng.count("4.00 ms worker time per scored row") == 2
    assert "CPU per scored row" not in eng


def test_run_all_rows_show_tree_memory_and_sampled_threads_against_the_ceiling(tmp_path):
    step = {"name": "gates", "exit": 0, "wall_s": 1.0, "threads": 5, "status": "done"}
    step |= {"peak_rss_mib_process": 100.0, "peak_rss_mib_tree_sampled": 300.0}
    step |= {"peak_threads_sampled": 57, "attempts": [{"exit": 0}]}
    (tmp_path / "steps.jsonl").write_text(json.dumps(step) + "\n")
    plan = {"mode": "eval", "workers": 5, "thread_ceiling": 20, "experiments": {}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    html, _ = rp.build_report(tmp_path)
    eng = _text(html.split("<section id=engineering>")[1].split("</section>")[0])
    # One row per launch with real columns; the thread note is stated once above the table.
    assert "step gates 1.0 300 5 none 57* 0 measured" in eng
    # What the ceiling counts is said once, as the footnote of the marked peaks (entry 123).
    assert eng.count("The registered ceiling (entry 123) counts configured threads") == 1
    assert "* The registered ceiling" in eng and "above the 20-thread ceiling" not in eng
    # A launch bound to another freeze, or started before this one, is labelled as earlier.
    fz = {"fingerprint": "f" * 64, "created_utc": "2026-01-02T00:00:00Z"}
    row = rp._launch_row(step | {"freeze_fingerprint": "e" * 64}, "eval", 20, fz)
    assert row[-1] == "earlier freeze (fingerprint eeeeeeeeeeee), not this run"
    early = step | {"attempts": [{"exit": 0, "started_utc": "2026-01-01T00:00:00Z"}]}
    assert rp._launch_row(early, "eval", 20, fz)[-1].startswith("earlier freeze: started")
    assert rp._launch_row(step | {"freeze_fingerprint": "f" * 64}, "eval", 20, fz)[-1] == ""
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


# ---------------------------------------------------------------------------------- E


def test_e_arms_and_exploratory_rows_are_named_in_plain_words():
    assert rp.e_arm_label("E1-tight-0.75") == "75% battery, tight cooling"
    assert rp.e_arm_label("E3-nominal-1.25") == "E3 cold start, 125% battery"
    label = rp.e_finite_label("storage_125_vs_100", "Nominal periodic 1.25 minus 1.00 (primary)")
    assert label == "E1 after 24 scripted cycles: battery 125% minus 100%, nominal cooling"
    assert "periodic" not in label and "primary" not in label
    assert rp.e_finite_label("interaction", "x").startswith("E1 after 24 scripted cycles: tight")
    assert (
        rp.e_finite_label("e3_125_vs_100", "E3 cold start 1.25 minus 1.00")
        == "E3 cold start: battery 125% minus 100%"
    )


def test_e_unavailable_reason_is_one_sentence_with_the_criteria_failed_everywhere():
    crit = {
        a: {
            "converged": 0,
            "parents": 8,
            "failing": {"charge": 8, "temperature": 8, "backlog_growth": 7, "pending_work": 0},
        }
        for a in ("E1-nominal-1.25", "E1-nominal-1.00")
    }
    reason = (
        "locked mask: periodic operation not demonstrated in development: 16 of 16 development "
        "arms did not converge (E1-nominal-1.25@1 (charge); E1-nominal-1.25@2 (charge); ...)"
    )
    out = rp.e_periodic_reason(crit, "storage_125_vs_100", reason)
    assert out.startswith(
        "None of the 16 development runs (2 arms × 8 parents) met the convergence rule at "
        "cycles 22–24"
    )
    for word in ("settle", "repeating", "steady", "stationar"):
        assert word not in out
    assert "the charge and temperature criteria failed in every one" in out
    assert "locked mask" not in out and "@" not in out
    assert out.endswith("(development columns of Table E4; runs/program/e/dev/analysis.json).")
    assert rp.e_periodic_reason({}, "storage_125_vs_100", "other reason") == "other reason"


def test_e_usable_energy_is_the_island_total_in_kwh():
    rows = [
        {"arm": "E3-nominal-1.25", "island_initial_usable_wh": [1000.0, 500.0]},
        {"arm": "E3-nominal-1.25", "island_initial_usable_wh": [2000.0, 1500.0]},
        {"arm": "E3-nominal-1.00", "island_initial_usable_wh": None},
    ]
    assert rp.e_usable_kwh(rows) == {"E3-nominal-1.25": 2.5}


def _e_row(arm, seed, cv, fin, stg, val, ot):
    return {
        "arm": arm,
        "seed": seed,
        "split_share": val / cv,
        "score": {
            "cohort_value": cv,
            "value_finished": fin,
            "value_staged": stg,
            "split_value": val,
            "value_on_time": ot,
        },
    }


def test_e_funnel_averages_each_parents_own_share_and_keeps_on_time_apart():
    rows = [
        _e_row("E1-nominal-1.00", 1, 10, 8, 7, 6, 10),
        _e_row("E1-nominal-1.00", 2, 30, 0, 0, 0, 3),
    ]
    f = rp.e_funnel(rows)["E1-nominal-1.00"]
    # (0.8 + 0) / 2, not 8 / 40
    assert f["finished"] == pytest.approx(0.4) and f["delivered"] == pytest.approx(0.3)
    assert f["on_time"] == pytest.approx(0.55)
    svg = rp.e_funnel_figure(rp.e_funnel(rows), ["E1-nominal-1.00", "E1-tight-1.00"])
    assert "100% battery, nominal cooling" in svg and "E1-nominal" not in svg
    assert (
        "class=legend" in svg and "not a stage" in svg and "staged for return by the cut end" in svg
    )
    # three legend swatches and three bars of the one arm with rows; no bars for the other
    assert svg.count('class="bar s') == 6 and 'class="mark s4"' in svg
    assert "tight cooling" not in svg


def test_e_typical_parent_and_its_trajectories_are_read_without_the_others(tmp_path):
    rows = [
        {"arm": "E1-nominal-1.00", "seed": s, "split_share": v}
        for s, v in ((5, 0.9), (3, 0.5), (4, 0.5), (9, 0.1))
    ]
    assert rp.e_typical_parent(rows) == 3  # lower median 0.5, lowest seed
    p = tmp_path / "trajectories.jsonl"
    p.write_text(
        json.dumps({"arm": "a", "seed": 3, "ticks": []}, separators=(",", ":"))
        + "\n"
        + json.dumps({"arm": "a", "seed": 33, "ticks": []})
        + "\n"
        + json.dumps({"arm": "b", "seed": 3, "ticks": []})
        + "\n"
    )
    assert [t["arm"] for t in rp.e_trajectories(p, 3)] == ["a", "b"]
    assert rp.e_trajectories(tmp_path / "missing.jsonl", 3) == []


def test_e_examples_and_diagnostics_use_readable_units():
    a = {
        "examples": {
            "changes": {
                "seed": 7,
                "share_1.00": 0.5,
                "share_1.25": 0.75,
                "difference_points": 25.0,
                "island_initial_usable_wh_1.00": [1500.0, 500.0],
                "island_reserve_time_cut_s": {"1.00": 30.0, "1.25": 0.0},
            },
            "does_not_change": None,
        }
    }
    t = _text(rp.e_examples_table(a))
    assert "more storage changes the outcome 7 0.500 0.750 +25.00 2.0 30 / 0" in t
    assert "more storage does not none found" in t
    diag = {
        "reserve_time_island_cut_s": {"E1-tight-0.75": 600.0},
        "thermal_throttle_s_island_run": {"E1-tight-0.75": 7200.0},
        "thermal_trips": {"E1-tight-0.75": 0.0},
        "min_reserve_margin_ppm_island": {"E1-tight-0.75": -25000.0},
        "peak_temp_mk_island": {"E1-tight-0.75": 317539.8},
    }
    html, zero = rp.e_resource_table(diag)
    t = _text(html)
    assert "75% battery, tight cooling 10.0 2.0 -2.5 317.5" in t
    assert "peak island temperature (K)" in t and "% of capacity" in t
    # a column that is zero in every arm is dropped and named; one with no values at all is
    # dropped without a claim about it
    assert zero == ["thermal trips (whole fleet)"] and "thermal trips" not in t
    assert "payload sheds" not in t


def test_e_tables_are_numbered_and_carry_the_disclosures(tmp_path):
    runs = tmp_path / "program"
    _, ev = tpr._e_runs(runs)
    s = rp.EStudy("")
    caps = [f.caption for f in s.tables(ev)]
    # Table E4b is the full convergence matrix beside Table E4's counts; E6 is optional.
    # E7 (entry 44's broader score) and E8 (energy balance) appear when the rows record them.
    names = [
        "Table E1",
        "Table E2",
        "Table E3",
        "Table E4",
        "Table E4b",
        "Table E5",
        "Table E6",
        "Table E7",
        "Table E8",
    ]
    got = [c.split(":")[0] for c in caps]
    assert got[:6] == names[:6] and got == [n for n in names if n in got]
    assert caps[1].startswith("Table E2: exploratory. No verdict.")
    assert "less of it is usable at larger factors" in caps[2]
    figs = s.figures(ev)
    nums = [f.caption.split(":")[0] for f in figs]
    assert nums[:2] == ["Figure E1", "Figure E2"]
    assert all(re.fullmatch(r"Figure E\d", n) for n in nums)


def test_e3_names_its_usable_energy_column_only_when_the_rows_record_it(tmp_path):
    """Rows without island_initial_usable_wh drop the column; the caption then says it is not
    shown instead of describing a last column that is absent."""
    runs = tmp_path / "program"
    _, ev = tpr._e_runs(runs)
    col = "usable energy above reserve at start, larger / smaller (kWh)"
    e3 = next(f for f in rp.EStudy("").tables(ev) if f.caption.startswith("Table E3"))
    assert col not in e3.html and "The last column" not in e3.caption
    assert "is not shown: these rows do not record it in watt-hours" in e3.caption
    rows = [json.loads(x) for x in (ev / "rows.jsonl").read_text().splitlines()]
    for r in rows:
        r["island_initial_usable_wh"] = [1500.0, 500.0]
    (ev / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    e3 = next(f for f in rp.EStudy("").tables(ev) if f.caption.startswith("Table E3"))
    assert col in e3.html and "The last column is the island's total starting energy" in e3.caption
    assert "is not shown" not in e3.caption


# ---------------------------------------------------------------------------------- D


def test_d_notes_matched_initial_weights_and_a_start_that_delivers_nothing():
    base = {
        "checkpoint": "init",
        "decisions": 100,
        "applied_mismatch": 3,
        "worst5_mean": 0.0,
        "p05": 0.0,
    }
    rows = [
        {**base, "algo": "ddqn", "trainer_seed": 1, "mean_split_share": 0.5},
        {**base, "algo": "ippo", "trainer_seed": 1, "mean_split_share": 0.5},
        {**base, "algo": "ddqn", "trainer_seed": 2, "mean_split_share": 0.0},
        {**base, "algo": "ippo", "trainer_seed": 2, "mean_split_share": 0.1},
    ]
    note = rp.d_init_note(rows)
    assert "identical for trainer seed 1." in note and "same weights" in note
    assert (
        "For Independent Double DQN, the initial policy of trainer seed 2 delivers nothing" in note
    )
    assert "not learning" in note
    # Per method and seed: a method whose start at that seed works is never named as dead.
    rows += [
        {**base, "algo": "ippo", "trainer_seed": 3, "mean_split_share": 0.0},
        {**base, "algo": "ddqn", "trainer_seed": 3, "mean_split_share": 0.0},
        {**base, "algo": "rippo", "trainer_seed": 3, "mean_split_share": 0.389},
    ]
    note = rp.d_init_note(rows)
    assert "For Independent Double DQN and IPPO, the initial policy of trainer seed 3" in note
    assert "Recurrent IPPO" not in note and "The initial policy of trainer seed" not in note
    assert rp._of(5, 8731) == "5 of 8,731" and rp._of(None, 3) == ""


def test_d_runs_table_shows_every_measurement_and_the_restart_check():
    rep = {
        "runs": [
            {
                "algo": "ddqn",
                "trainer_seed": 1,
                "decisions": 1000009,
                "overshoot": 9,
                "episodes": 5,
                "gradient_updates": 6,
                "cpu_s": 321.6,
                "peak_rss_mib": 2075.0,
                "restarts": 0,
                "train_applied_mismatch": 12,
            },
        ],
        "restart_check": {
            "equivalent": True,
            "parents": "integration",
            "trainer_seed": 7,
            "methods": {"ddqn": {"metrics_equal": True, "parameters_equal": True, "waves": 3}},
        },
    }
    t = _text(rp.d_runs_table(rep))
    assert "1,000,009 9 5 6 322 2,075 0 12 of 1,000,009 passed" in t
    note = rp.d_restart_note(rep)
    assert note.startswith("restart check passed") and "3 training waves" in note
    assert rp.d_restart_note({}) == "restart check was not run."


# ---------------------------------------------------------------------------------- F


def test_f_label_quality_reads_the_sealed_statistics_per_reported_split():
    sealed = {
        "statistics": {
            "splits": {
                "train": {"rows": 10},
                "test": {
                    "rows": 200,
                    "parents": 50,
                    "decisive_rows": 90,
                    "fully_tied_rate": 0.5,
                    "index_decided_rate": 0.04,
                    "rule_out_rows": 30,
                },
            }
        }
    }
    assert rp.f_label_quality(sealed) == [["test", "200", "50", "90", "50.0%", "4.0%", "15.0%"]]


def _fork_row(split, stratum, shares, decisive=True, changed=True):
    cands = [
        {
            "id": i,
            "input_bytes": 0,
            "share": s,
            "receipt": [1] * 4,
            "trouble": [0] * 4,
            "violation": [0] * 4,
        }
        for i, s in enumerate(shares)
    ]
    return {
        "stratum": stratum,
        "fork": {
            "candidates": cands,
            "decisive": decisive,
            "rule_action": 0,
            "audit": {"split": split, "salt_changed_episode": changed},
        },
    }


def test_f_salt_pairs_count_rows_whose_optimal_set_depends_on_the_salt_pair(tmp_path):
    rows = [
        _fork_row("test", "A2", [[1, 1, 0, 0], [0, 0, 1, 1]]),  # salts 1-2 pick 0, 3-4 pick 1
        _fork_row("test", "A2", [[1, 1, 1, 1], [0, 0, 0, 0]]),  # stable
        _fork_row("test", "A2", [[1, 1, 0, 0], [0, 0, 1, 1]], changed=False),  # deterministic
        _fork_row("test", "A2", [[1, 1, 0, 0], [0, 0, 1, 1]], decisive=False),
        _fork_row("train", "A2", [[1, 1, 0, 0], [0, 0, 1, 1]]),  # not a reported split
        _fork_row("dev", "judgment", [[1, 1, 0, 0], [0, 0, 1, 1]]),
    ]
    p = tmp_path / "rows.jsonl"
    _rows(p, rows)
    assert rp.f_salt_pairs(p) == [
        ["dev", "judgment", "1", "1", "100.0%"],
        ["test", "A2", "2", "1", "50.0%"],
    ]


def test_f_a_locked_contender_without_a_logged_scoring_is_listed_as_not_scored(tmp_path):
    lock = {"contenders": {"c_ranker": {"status": "locked"}, "q": {"status": "withdrawn"}}}
    (tmp_path / "sealed").mkdir()
    (notes,) = [rp.f_not_scored(tmp_path, lock)]
    assert notes == [
        (
            "c_ranker is locked, not scored: no offline scoring of it is logged under this model lock "
            "(sealed/unsealed.jsonl), so no score of it is shown."
        )
    ]
    (tmp_path / "sealed" / "unsealed.jsonl").write_text(
        json.dumps({"command": "score", "model": "c_ranker", "unsealed_utc": "T"}) + "\n"
    )
    assert rp.f_scored(tmp_path, "c_ranker") == "T" and rp.f_not_scored(tmp_path, lock) == []
    sec = rp.Section(
        "f",
        "F",
        "",
        rp.Status("complete", {}, "ok"),
        "eval",
        None,
        [],
        [],
        [],
        "",
        notes=["c_ranker is locked, not scored: x"],
    )
    assert "c_ranker is locked, not scored" in rp._not_run_section([sec], {})


def _f_scored(d: Path, *, better: bool = False) -> tuple[str, Path]:
    """A locked contender scored after the lock, as `f_score score` leaves it: a logged
    unsealing and the bound score file (fixture values)."""
    from test_program_report_reading import _contenders, _f_run

    from oal.program import f_corpus, f_score, f_seal

    _f_run(d)
    cont = _contenders()
    name = next(n for n, c in cont.items() if c["status"] == "locked")
    f_seal.write_lock(d, cont)
    sealed, _ = f_seal.unseal(
        d, f_corpus.load_config(), command="score", model=name, detail={"answers_sha256": "a" * 64}
    )
    table = json.loads(json.dumps(sealed["baselines"]["table"]))
    mine = {"rows": 9, "parents": 4, "strict": 0.375, "set": 0.625, "share_regret": 0.015625}
    mine |= {"receipt_regret": 0.0, "rule_agree": 0.5, "unsafe": 0.0, "missing": 0.0}
    table["test"]["decisive"][name] = mine
    # A split the contender never answered has no contender row.
    table["dev"] = {"all": {name: mine | {"missing": 9.0, "set": 0.0}}}
    table["test"]["all"] = {name: mine, "rule": {"rows": 9, "share_regret": 0.03125}}
    doc = {
        "schema": f_score.SCORE_SCHEMA,
        "model": name,
        "table": table,
        "seed_summaries_decisive_test": {"1": mine, "2": mine, "3": mine},
        "decisive_test_advantage": {
            "decisive_rows": 1234,
            "parents": 56,
            "point": 0.0125,
            "lower": -0.0375,
            "upper": 0.0625,
            "draws": 50000,
            "best_baseline_point": "rule",
        },
        "better_than_rule_on_decisive_offline_test_choices": better,
        "reasons": [] if better else ["lower bound <= 0"],
        "declared_seeds": [1, 2, 3],
        "sealed_commitment": json.loads((d / "freeze.json").read_text())["sealed"]["commitment"],
    }
    path = f_score.write_bound_score(d, doc, *f_score.last_unsealing(d))
    return name, path


def test_f_shows_a_scored_contender_beside_the_baselines_with_seeds_rule_and_verdict(tmp_path):
    d = tmp_path / "f" / "eval"
    name, _ = _f_scored(d)
    s = rp.FStudy("")
    frags = s.tables(d)
    html = " ".join(f.html for f in frags)
    assert "scored (logged " in html and "beside the baselines below" in html
    assert f"{name} (contender, seeds averaged)" in html and "62.5%" in html
    assert "dev, all rows" not in html
    (seeds,) = [f for f in frags if f.caption.startswith(f"Contender {name}, per training seed")]
    assert seeds.html.count("62.5%") == 3
    claim = next(c for c in s.claims(d) if c.decision.startswith(f"Contender {name}"))
    assert claim.outcome == "not better than the rule on decisive offline test choices"
    assert claim.rule == rp.F_CONTENDER_RULE and "lower bound strictly above zero" in claim.rule
    assert claim.detail.startswith(
        "decisive test set-accuracy advantage over the best baseline (rule): +1.2 points "
        "[-3.8, +6.2] (95%), n = 1,234 decisive rows; all 56 test parents resampled whole "
        "(those without a decisive row add none), 50,000 draws"
    )
    assert "Not met: lower bound <= 0." in claim.detail
    assert s.not_scored(d) == []
    # The opening states the same registered result the section shows.
    assert s.headline(d).endswith(
        f" Contender {name} (simulated): not better than the rule on decisive offline test "
        "choices: +1.2 points [-3.8, +6.2] (95%), n = 1,234 decisive test rows."
    )


def test_f_opening_names_no_contender_whose_score_does_not_verify(tmp_path):
    d = tmp_path / "f" / "eval"
    name, path = _f_scored(d, better=True)
    s = rp.FStudy("")
    assert f"Contender {name} (simulated): better than the rule" in s.headline(d)
    doc = json.loads(path.read_text())
    doc["binding"]["lock_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    assert "Contender" not in s.headline(d)


def test_f_a_logged_scoring_without_a_matching_score_file_is_said_in_the_cell_and_not_run(
    tmp_path,
):
    d = tmp_path / "f" / "eval"
    name, path = _f_scored(d)
    doc = json.loads(path.read_text())
    doc["binding"]["lock_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    s = rp.FStudy("")
    html = " ".join(f.html for f in s.tables(d))
    assert "scoring logged" in html and "does not match: another model lock" in html
    assert "contender, seeds averaged" not in html
    assert not [c for c in s.claims(d) if c.decision.startswith("Contender")]
    (note,) = s.not_scored(d)
    assert note.startswith(f"{name}: scoring logged ") and "score is not shown" in note
    sec = rp.Section(
        "f", "F", "", rp.Status("complete", {}, "ok"), "eval", None, [], [], [], "", notes=[note]
    )
    assert "score is not shown" in rp._not_run_section([sec], {})
    path.unlink()
    html = " ".join(f.html for f in s.tables(d))
    assert f"no score file (scores/{name}.json)" in html
    # Baseline rows that differ from the sealed ones are refused too.
    name, path = _f_scored(tmp_path / "g" / "eval")
    doc = json.loads(path.read_text())
    doc["table"]["test"]["decisive"]["rule"]["set"] = 0.99
    path.write_text(json.dumps(doc))
    html = " ".join(f.html for f in s.tables(tmp_path / "g" / "eval"))
    assert "its baseline rows differ from the sealed baselines" in html


def test_f_shows_nothing_of_a_score_while_the_lock_is_pending(tmp_path):
    from test_program_report_reading import _f_run

    from oal.program import f_score

    d = tmp_path / "f" / "eval"
    _f_run(d)
    # A score file with no lock and no logged unsealing is never read.
    p = f_score.score_path(d, "c_ranker")
    p.parent.mkdir()
    p.write_text(json.dumps({"schema": f_score.SCORE_SCHEMA, "model": "c_ranker"}))
    s = rp.FStudy("")
    text = " ".join(f.html + f.caption for f in s.tables(d))
    assert "contender" not in text.lower() and "scor" not in text.replace("sealed", "")
    assert not [c for c in s.claims(d) if c.decision.startswith("Contender")]


def test_the_gate_table_names_each_check_its_result_and_its_studies(tmp_path, a_eval_namespace):
    """G0 to G6: what section 1.2 requires, the result on the frozen build, the experiments that
    need each, and the sentence that G6 passing is not the rental conditions being met."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    html, _ = rp.build_report(runs)
    gates = _text(html.split("<section id=gates>")[1].split("</section>")[0])
    assert "G0 kernel Golden split counts for all 31 window lengths" in gates
    assert "passed on the frozen build A, B, C, D, E, F" in gates
    assert "G5 mission" in gates and "passed on the frozen build E" in gates
    assert "G6 rental preparation Dataset validation, CPU exact resume" in gates
    assert rp.G6_NOT_RENTAL in gates
    assert "Its passing is not the rental conditions of section 7 being met" in rp.G6_NOT_RENTAL
    assert "<a href='#gates'>Entry gates</a>" in html
    rows = rp.gate_rows({"gates": {"gates": {"G1": {"status": "failed"}}}}, rp._protocol_text())
    assert [r[0][:2] for r in rows] == list(rp.GATE_NAMES)
    assert rows[1][2].startswith("failed on commit") and rows[0][2] == "not recorded"
    assert rows[6][3] == "F's rental decision (not F's scoring)"


def _b_study(ranges, cells, state="complete") -> rp.BStudy:
    b = rp.BStudy("")
    summary = {"ranges": ranges, "label": FIXTURE, "rows": 640 * len(cells), "cells": len(cells)}
    b._summary = lambda _d: summary  # type: ignore[method-assign]
    b._cells = lambda _d: cells  # type: ignore[method-assign]
    b.status = lambda _d: rp.Status(state, {}, "r")  # type: ignore[method-assign]
    return b


def test_b_range_table_carries_each_decision_and_counts_identical_relays_once():
    """Table B2 holds each registered decision with its reason; the decision list above it is
    not repeated, and reserved and shared relays with identical counts share one row."""
    ranges, cells = [], []
    for wl in ("light", "heavy"):
        for rel in ("reserved", "shared"):
            gap = 30.0 if wl == "light" else None
            for mode in ("fixed", "next_return"):
                ranges.append(
                    {
                        "policy": "retry_immediately",
                        "workload": wl,
                        "relay": rel,
                        "deadline_mode": mode,
                        "longest_demonstrated_gap_min": gap,
                        "statement": "demonstrated from 0 to 30 minutes" if gap else "none",
                        "reason": f"{wl} reason",
                    }
                )
            for g in (0, 10):
                n = 640 if gap else (100 if rel == "reserved" else 101)
                cells.append(_b_cell("retry_immediately", wl, rel, g, n))
    b = _b_study(ranges, cells)
    (b2, *_) = b.tables(Path("unused"))
    text = _text(b2.html)
    assert "light workload, reserved and shared relays (identical fixed-deadline counts)" in text
    assert "light reason" in text and "why (fixed deadlines)" in text
    assert "heavy workload, reserved relay" in text and "heavy workload, shared relay" in text
    assert (
        "Relays share one row when their fixed-deadline success counts are identical at every "
        "gap" in b2.caption
    )
    assert "their return-aligned counts can still differ" in b2.caption
    assert "made no difference" not in b2.caption  # the design reading is body text
    claims = b.claims(Path("unused"))
    assert len(claims) == 2 and claims[0].outcome == (
        "a demonstrated range in 2 of 4 fixed-deadline decisions"
    )


def test_status_lines_are_one_sentence():
    sec = rp.Section(
        "a",
        "A",
        "",
        rp.Status(
            "complete",
            {"parents_planned": 1024, "parents_present": 1024, "rows": 9, "missing_cells": 0},
            "complete held-out matrix",
        ),
        "eval",
        rp.Status("development", {}, "development parents only"),
        [],
        [],
        [],
        "",
    )
    line = _text(rp._status_line(sec)).strip()
    assert line == (
        "Complete: held-out matrix; on the held-out evaluation parents, 1,024 of 1,024 "
        "planned parents, 9 rows, 0 missing cells."
    )
    page = _text(rp.render_section(sec, 1))
    assert rp.dev_line(sec) in page and "development parents only" not in page
    assert "Complete. " not in page and "Development only, " not in page


def test_a2_panels_state_shared_definitions_once_and_the_pooling_against_table_a1():
    def fig(cap, desc):
        return rp.Fragment("figure", f"<svg><desc>{desc}</desc></svg>", cap, "simulated")

    shared = "Value-weighted over the conditions. Stages are linked by attempt."
    figs = [
        fig("Figure A2: finished.", shared + " Finished only."),
        fig("Figure A2: staged.", shared + " Staged only."),
        fig("Figure A2: on time.", "Value-weighted over the conditions. On time only."),
    ]
    out = [rp._with_desc(f) for f in rp.a2_shared_once(figs)]
    assert rp.A2_POOLED in out[0].caption and "Stages are linked" in out[0].caption
    for f in out[1:]:
        assert rp.A2_POOLED not in f.caption and "Stages are linked" not in f.caption
        assert "Value-weighted" not in f.caption
        assert f.caption.endswith("Weighting and stages as in the first Figure A2.")
    assert "Staged only." in out[1].caption and "On time only." in out[2].caption
    assert "not comparable with the shares of Table A1" in rp.A2_POOLED
    # A figure that states its pooling against Table A1 in its own description (as a_rules
    # draws it) carries that statement once, not a second time from the report.
    own = (
        "1024 parents; pooled by job value over the nine family-cut conditions of each return "
        "regime, so long cuts count more: not comparable with the equal-weight shares of Table "
        "A1. Stages are linked by attempt."
    )
    figs = [fig("Figure A2: finished.", own), fig("Figure A2: staged.", own)]
    first = rp._with_desc(rp.a2_shared_once(figs)[0]).caption
    assert rp.A2_POOLED not in first and first.count("not comparable with") == 1


def test_f1_names_checks_in_plain_words_with_the_recorded_name_apart(tmp_path):
    from test_program_report_reading import _f_run

    d = tmp_path / "f" / "eval"
    _f_run(d)
    (f1, *_) = rp.FStudy("").tables(d)
    text = _text(f1.html)
    assert "check kind result required recorded as" in text  # no dry run: no "how" column
    assert "enough decisive rows in the test split corpus gate pass at least 150" in text
    assert "test_decisive" in text.split("enough decisive rows in the test split")[1]
    assert "the production corpus is frozen pipeline condition pass" in text
    assert "a fresh price quote rental preparation not attempted on this CPU host" in text


def test_d_initial_policy_notes_are_body_text_not_the_d1_caption(tmp_path):
    from test_d_rl_program import make_pilot

    from oal.program import d_rl

    full = tmp_path / "eval"
    d_rl.analyze(make_pilot(full / "pilot"), resamples=200)
    s = rp.DStudy("")
    d1 = s.tables(full)[0]
    assert "same weights" not in d1.caption and "delivers nothing" not in d1.caption
    rep = json.loads((full / "pilot" / "report" / "report.json").read_text())
    note = rp.d_init_note(rep["evaluation"]).strip()
    assert d1.notes == ((note,) if note else ())  # right below Table D1


# ---------------------------------------------------------------------------------- A figures


def test_a1_forest_puts_the_aggregate_first_and_fits_a_phone():
    table = [
        {"policy": "edf_pull", "condition": "A1 2m ample", "vs_local_pp": "+1.00 [+0.50, +1.50]"},
        {"policy": "edf_pull", "condition": "A1 2m scarce", "vs_local_pp": "+9.00 [+8.00, +10.00]"},
        {
            "policy": "edf_pull",
            "condition": "PRIMARY aggregate (9 ample, w=1/9)",
            "vs_local_pp": "+3.00 [+2.00, +4.00]",
        },
        {"policy": "local_only", "condition": "A1 2m ample", "vs_local_pp": "n/a"},
    ]
    rows = rp.a_forest_data(table, "vs_local_pp")
    assert [c for c, _ in rows] == ["Aggregate", "A1 2m"]
    assert rows[0][1] == [("edf_pull", 3.0, 2.0, 4.0)]
    svg = rp.a_forest_svg(rows, ["local_only", "static_split", "edf_pull"], "local_only")
    assert (
        'class="chart fit"' in svg and "edf_pull Aggregate: +3.00 [+2.00, +4.00] (Bonferroni" in svg
    )
    assert svg.count('<g class="ref">') == 3 and "edf_pull compute surprise, 2 min:" in svg


def test_a_uncut_comparison_is_a_table_from_the_analysis(a_eval_namespace, tmp_path):
    runs = tmp_path / "program"
    ev = _bind(runs, "a")
    _a_analyse(ev, a_eval_namespace)
    s = json.loads((ev / "analysis" / "summary.json").read_text())
    u = s["uncut_ratio"]
    assert set(u) == {p["name"] for p in s["policies"]}
    assert all({"pairs", "omitted", "below_1", "p5", "median"} <= set(x) for x in u.values())
    a = rp.AStudy("")
    tables = a.tables(ev)
    assert tables[-1].caption.startswith("Table A2: the uncut comparison of Figure A3")
    figs = a.figures(ev)
    assert not any("uncut comparison" in f.caption for f in figs)
    assert sum(f.caption.startswith("Figure A1") for f in figs) == 2
    assert 'class="chart fit"' in figs[0].html


# ----------------------------------------------------------------------- registered outputs


def _e_full(runs: Path) -> Path:
    """E development and evaluation runs whose rows carry every section 6 output: the primary
    and the broader pending-work score (entry 44), the cohort funnel and a trajectory for every
    parent."""
    from test_program_e_mission import DEV, EVAL, _parents, _run, _write

    from oal.program import e_mission as em

    def full(rows):
        for r in rows:
            s = r["score"]
            s.update(cohort_value=10, split_value=s["value_on_time"], split_share=r["split_share"])
            r["split_scorer"] = {"split_share": r["split_share"] * 0.9}
            r["mission"].update(
                fleet_energy_incident={"harvested_j": 7.2e6, "curtailed_j": 3.6e6, "deficit_j": 0},
                outside_jobs=4,
                outside_moved=1,
                outside_unfinished=2,
                island_exported=1,
            )
        return rows

    def every_trajectory(d: Path, seeds) -> None:
        one = [json.loads(x) for x in (d / "trajectories.jsonl").read_text().splitlines()]
        (d / "trajectories.jsonl").write_text(
            "".join(json.dumps(dict(t, seed=s)) + "\n" for s in seeds for t in one)
        )

    dev, ev = runs / "e" / "dev", runs / "e" / "eval"
    _write(dev, full(_parents(DEV, {"E1-nominal-1.25": 0.05})), _run("dev", DEV))
    _bind(runs, "e")
    _write(ev, full(_parents(EVAL, {"E1-nominal-1.25": 0.05}, split="eval")), _run("eval", EVAL))
    every_trajectory(ev, EVAL)
    em.lock_mask(dev)
    em.analyse(ev, dev=dev, resamples=500)
    return ev


def test_full_a_and_e_reports_show_every_registered_table_and_figure(a_eval_namespace, tmp_path):
    """Every output the registry lists as a table or figure of a complete A or E study is on the
    page, linked from the registered-outputs section by its anchor."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    _e_full(runs)
    text = rp.PROTOCOL.read_text(encoding="utf-8")
    sections, ctx = rp.collect(runs, text)
    states = {s.letter: s.status.state for s in sections}
    assert states["a"] == "complete" and states["e"] == "complete", states
    resolved = rp.resolve_outputs(sections, ctx, text)
    listed = [r for r in resolved if r.output.letter in "ae" and r.output.how == "caption"]
    assert len(listed) >= 18
    missing = [r.output.output for r in listed if r.state != "shown"]
    assert not missing, missing
    html = rp.render(sections, ctx, runs, text)
    for r in listed:
        assert f"id='{r.where}'" in html and f"<a href='#{r.where}'>" in html, r.where
    assert "<a href='#table-e7'>Table E7</a>" in html


def _complete_section(letter: str, captions, sealed: str = "") -> rp.Section:
    frags = [rp.Fragment("table", "<table></table>", c, "simulated", "complete") for c in captions]
    return rp.Section(
        letter,
        "T",
        "Q",
        rp.Status("complete", {}, "r"),
        "eval",
        None,
        [],
        frags,
        [],
        "",
        sealed=sealed,
    )


def test_a_registered_output_absent_from_a_complete_study_is_missing_and_listed():
    """A complete study without one of its registered tables yields "missing", in the outputs
    section and under Everything not run; a study not run explains itself once, not per output."""
    e = _complete_section("e", ["Table E1: x", "Table E2: x"])
    resolved = rp.resolve_outputs([e], {})
    by = {r.output.output: r for r in resolved}
    assert by["Periodic-state contrasts"].state == "shown"
    assert by["Periodic-state contrasts"].where == "table-e1"
    gone = by["Broader pending-work score beside the split share"]
    assert gone.state == "missing"
    page = rp._outputs_section(resolved) + rp._not_run_section([e], {}, resolved)
    assert "<strong>missing</strong>" in page
    assert (
        "Experiment E: Broader pending-work score beside the split share (entry 44): MISSING"
        in (page)
    )
    # The profile is listed under "Not run", with the reason; the placement screen, which ran
    # separately with its own record, is not, and its row says where it is.
    not_run = page[page.index("<h3>Not run</h3>") :]
    assert "Execution profile (section 8): no profile record" in not_run
    assert "Placement screen" not in not_run
    assert "<td>run separately</td>" in page and rp.PLACEMENT_RECORD in page
    a = rp.Section("a", "T", "Q", rp.Status("not_run", {}, "no rows"), "none", None, [], [], [], "")
    resolved = rp.resolve_outputs([a], {})
    assert all(r.state == "not_run" for r in resolved if r.output.letter == "a")
    assert "Table A1, policy and condition rows" not in rp._not_run_section([a], {}, resolved)


def test_f_protected_outputs_are_sealed_until_the_unsealing_not_missing():
    f = _complete_section(
        "f", ["Rental checks of section 7 (ruling C)."], "sealed until the model lock (ruling C)"
    )
    by = {r.output.output: r for r in rp.resolve_outputs([f], {})}
    assert by["Rental checks"].state == "shown"
    for name in (
        "The four baselines",
        "Byte preference with mean excess",
        "Realised regime counts",
    ):
        assert by[name].state == "sealed" and "ruling C" in by[name].where
    opened = _complete_section("f", ["Rental checks of section 7 (ruling C)."])
    by = {r.output.output: r for r in rp.resolve_outputs([opened], {})}
    assert by["The four baselines"].state == "missing"


def test_every_registered_caption_pattern_is_written_somewhere_in_the_program_code():
    """A pattern no caption can match would leave an output missing for ever."""
    src = "".join(
        p.read_text(encoding="utf-8") for p in sorted(Path(rp.__file__).parent.glob("*.py"))
    )
    flat = re.sub(r'"\s*\n\s*(?:f)?"', "", src)  # implicit concatenation across lines
    for o in rp.REGISTERED_OUTPUTS:
        if o.how != "caption":
            continue
        for piece in re.sub(r"\\b|\^|:$", "", o.spec).split(".*"):
            assert piece.strip() and piece.strip() in flat, (o.output, piece)


def test_profile_and_placement_records_are_shown_with_their_labels():
    band = {"median": 10.0, "min": 9.0, "max": 11.0}
    prof = {
        "schema": "oal.program.profile/1",
        "status": "complete",
        "registered_settings": True,
        "quiet": False,
        "quiet_label": "not quiet: other load above two cores",
        "host": {"physical_cores": 12, "logical_cpus": 24},
        "settings": {"workers": [1, 6, 12, 24]},
        "summary": [
            {
                "workload": "a_sweep",
                "workers": 12,
                "repetitions": 3,
                "episodes_per_s": band,
                "decisions_per_s": band,
                "simulated_s_per_wall_s": band,
                "cpu_s_per_parent": band,
                "episode_wall_s_median": band,
                "episode_wall_s_p95": band,
                "peak_rss_mib_max": 512.0,
                "speedup_vs_fewest_workers": 7.5,
                "stable": True,
            }
        ],
        "digests": {"identical": True, "checks": [{}, {}], "mismatches": []},
        "recommendation": {"workers": 12, "rule": "Smallest stable count near the fastest."},
    }
    page = rp._profile_section({"profile": prof})
    assert "<section id=profile>" in page and "ev-measured" in page
    assert "10.0 (9.0 to 11.0)" in page and "7.50" in page
    assert "Advisory worker count: 12." in page and "not quiet" in page
    # The record's own reason and its memory caveat are shown with the count.
    why = "12 workers: within 5% of the fastest stable count at or below the 12 physical cores."
    floor = "Every run is forked from a small launcher, so no run reports less than the floor."
    rec = dict(prof["recommendation"], reason=why)
    page = rp._profile_section({"profile": dict(prof, recommendation=rec, peak_rss_note=floor)})
    assert f"Advisory worker count: 12. {why} Smallest stable count" in page
    assert floor in page
    none = {"workers": None, "reason": "No recommendation: an event digest differs"}
    page = rp._profile_section({"profile": dict(prof, recommendation=none)})
    assert "No worker count recommended: an event digest differs." in page
    assert "Not run" in rp._profile_section({}) and "run_profile.sh" in rp.profile_problem(None)
    assert "Not run" in rp._profile_section({}) and "Not run" in rp._profile_section(
        {"profile": dict(prof, schema="other/1")}
    )
    gain = {"estimate": 1.5, "lower": -0.5, "upper": 3.5, "n": 30}
    place = {
        "schema": "oal.explore.placement-screen/1",
        "rstar_mean_split_share": 0.5,
        "blocks": {
            "A": {
                "salts": [1, 2],
                "depth1_gain_pp": gain,
                "depth2_gain_pp": gain,
                "depth_increment_pp": gain,
                "cue_replay_gain_pp": gain,
                "pass": False,
                "failures": ["block A: depth-2 gain below the bar"],
            }
        },
        "pass": False,
        "verdict": "fail: stop, no rental recommendation.",
    }
    page = rp._placement_section({"placement": place})
    assert "<section id=placement>" in page and "ev-simulated" in page
    assert "+1.50 [-0.50, +3.50]" in page and "development parents, exploratory" in page
    assert "fail: stop, no rental recommendation." in page and "depth-2 gain below" in page
    by = {r.output.output: r for r in rp.resolve_outputs([], {"profile": prof, "placement": place})}
    assert by["Execution profile"].state == "shown" and by["Placement screen"].state == "shown"


def test_e_pending_work_and_energy_tables_per_arm():
    rows = [
        {
            "arm": "E1-nominal-1.00",
            "score": {"split_share": 0.8},
            "split_scorer": {"split_share": 0.6},
            "mission": {
                "fleet_energy_incident": {"harvested_j": 3.6e6, "curtailed_j": 7.2e6},
                "energy_residual_max": 0,
                "outside_jobs": 3,
            },
        }
    ]
    t = rp.e_pending_table(rows)
    assert "80.0" in t and "60.0" in t and "-20.0" in t and "pending-work score, broader" in t
    assert "Entry 44" in rp.E_PENDING_REASON
    t = rp.e_energy_table(rows)
    assert ">1.00<" in t and ">2.00<" in t and "harvested, fleet, incident (kWh)" in t
    assert "jobs held outside the arc" in t and "deficit" not in t  # unrecorded: no column
    assert rp.e_pending_table([{"arm": "x", "score": {"split_share": 1}}]) == ""


def test_f_byte_preference_and_realised_counts_from_the_sealed_statistics():
    sealed = {
        "statistics": {
            "splits": {
                "test": {
                    "rows": 200,
                    "parents": 20,
                    "rule_adds_bytes_rate": 0.25,
                    "mean_bytes_excess": 3.5,
                    "regimes_by_stratum": {"A1": {"c10_ample": 120, "c10_scarce": 80}},
                }
            }
        }
    }
    assert rp.f_byte_preference(sealed) == [["test", "200", rp._pct(0.25), "3.5"]]
    assert rp.f_regime_counts(sealed) == [
        ["test", "20", "A1", "c10_ample 120, c10_scarce 80", "200"]
    ]
    assert rp.f_byte_preference({}) == [] and rp.f_regime_counts({}) == []


def test_a_resources_and_the_entire_tuning_grid(tmp_path):
    t = rp.a_resource_table([{"policy": "edf_pull", "fallbacks": 0, "control_bytes_mean": 12}])
    assert "control bytes (per episode)" in t and "thermal throttles" not in t
    assert rp.a_resource_table([{"policy": "x"}]) == ""
    run = tmp_path / "a" / "eval"
    run.mkdir(parents=True)
    (run / "rstar.json").write_text(
        json.dumps(
            {
                "grid": [
                    {
                        "energy_multiplier": 1,
                        "thermal_multiplier": 2,
                        "spec": "ra@1,2",
                        "mean_split_share": 0.5,
                        "hard_violations": 0,
                        "total_penalty": 3,
                    },
                    {
                        "energy_multiplier": 2,
                        "thermal_multiplier": 2,
                        "spec": "ra@2,2",
                        "mean_split_share": 0.4,
                        "hard_violations": 0,
                        "total_penalty": 4,
                    },
                ],
                "resource_aware": "ra@2,2",
                "selection_rule": "highest mean",
                "rstar_name": "edf_pull",
            }
        )
    )
    html, cap = rp.a_tuning_grid(run)
    assert (
        html.count("<tr>") == 3 and html.count(">chosen<") == 2 and "The entire tuning grid" in cap
    )
