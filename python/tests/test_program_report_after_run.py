"""The report rebuilt after the registered run (adviser's ruling after the run, sections 1, 2, 3
and 7; docs/amendments-after-run.md): what it adds and corrects without changing a number. Every
row and number here is a synthetic test fixture; none is a result."""

from __future__ import annotations

import hashlib
import html as htmllib
import json
from pathlib import Path

import pytest

from oal.program import f_seal
from oal.program import report as rp

SUPPLEMENT = """# After the run

| # | Section | Registered → what happened | Effect on claims | Class |
|---|---|---|---|---|
| 187 | §§1,8 | Resource constraint. Three studies configured more threads. | Disclosure. | D |
| 188 | §3 | Feasibility of the primary hypothesis. The design made it unattainable. | Kept. | D |
"""
COMMIT, LATER = "a" * 40, "b" * 40


def _supplement(root: Path) -> Path:
    path = root / rp.AFTER_RUN_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SUPPLEMENT, encoding="utf-8")
    return root


def _finished_freeze(commit: str = COMMIT) -> dict:
    return {
        "mode": "eval",
        "native_module_sha256": "x",
        "binaries_sha256": {b: "x" for b in rp.PRODUCTION_BINARIES},
        "frozen": True,
        "work_tree_clean": True,
        "fingerprint": "f",
        "git_revision": commit,
    }


def _section(letter: str, state: str = "complete") -> rp.Section:
    return rp.Section(letter, "T", "Q", rp.Status(state, {}, "r"), "eval", None, [], [], [], "")


# ------------------------------------------------------------------ entries after the run


def test_entries_after_the_run_come_from_their_own_record_and_a_missing_record_gives_none(
    tmp_path,
):
    assert rp.after_run_entries(tmp_path) == []
    entries = rp.after_run_entries(_supplement(tmp_path))
    assert [e[0] for e in entries] == ["187", "188"]
    assert entries[1][1] == "§3" and entries[0][-1] == rp.AFTER_RUN_RECORD
    assert rp._entry_title(entries[1]) == "Feasibility of the primary hypothesis"
    # The repository's own record holds both, after the 186 the freeze binds.
    assert [e[0] for e in rp.log_entries()][-3:] == ["186", "187", "188"]


def test_entry_n_finds_187_and_188_and_a_cited_entry_no_log_holds_refuses_the_page(tmp_path):
    every = rp.deviation_entries() + rp.after_run_entries(_supplement(tmp_path))
    assert rp.entry_ref(187, every) == "<a href='#entry-187'>entry 187</a>"
    assert rp.entry_ref(186, every) == "entry 186"
    assert rp.cited_entries("entries 187 and 188; entry 23; entries 145, 147 to 150") == [
        187,
        188,
        23,
        145,
        147,
        150,
    ]
    rp.check_citations("<p>as entries 187 and 188 record (entry 23)</p>", every)
    with pytest.raises(rp.CitationError, match="entry 189, which is not in the log"):
        rp.check_citations("<p>entry 189</p>", every)
    with pytest.raises(rp.CitationError):
        rp.entry_ref(189, every)


def test_entries_after_the_run_have_their_own_dated_section_apart_from_the_frozen_log(tmp_path):
    entries = rp.after_run_entries(_supplement(tmp_path))
    html = rp._after_run_section(entries, 186)
    assert html.startswith("<section id=after-run>")
    assert "<h2>After the run: deviation entries 187 and 188</h2>" in html
    assert "id='entry-187'" in html and "id='entry-188'" in html
    assert "Written after the registered run, with its results known" in html
    assert "does not apply to them" in html
    assert rp._after_run_section([], 186) == ""


# ------------------------------------------------------------------ changed after the run


def test_changed_after_the_run_is_shown_only_for_a_finished_freeze_built_by_another_commit():
    fz = _finished_freeze()
    assert rp.freeze_problem(fz) is None
    assert rp.after_run_rebuild(fz, LATER)
    assert not rp.after_run_rebuild(fz, COMMIT)
    assert not rp.after_run_rebuild(fz | {"mode": "dev"}, LATER)
    assert not rp.after_run_rebuild(fz | {"git_revision": ""}, LATER)
    assert not rp.after_run_rebuild(None, LATER)
    assert not rp.after_run_rebuild(fz, "unknown")
    link = "<a href='#changed'>What changed</a>"
    assert link in rp._overview([], rebuilt=True) and link not in rp._overview([])


def test_the_changed_section_names_both_commits_the_original_hash_and_every_change(tmp_path):
    page = rp._changed_section(tmp_path, _finished_freeze(), LATER, False)
    text = htmllib.unescape(page)
    assert page.startswith("<section id=changed><h2>Changed after the run</h2>")
    assert f"<dt>Frozen experiment commit</dt><dd>{COMMIT}</dd>" in page
    assert f"<dt>Reporting commit</dt><dd>{LATER}</dd>" in page
    assert "No estimate, interval, count, denominator, figure value, decision or verdict" in text
    assert "two added tables and two added sections;" in text
    assert "entry 187" in text and "entry 188" in text
    for line in rp.changes_after_run():
        assert f"<li>{line}</li>" in text
    assert "Three report hashes" in text and f_seal.SCRUB_RECORD in text


def test_a_rebuilt_report_without_the_post_run_record_cites_no_post_run_entry(
    tmp_path, monkeypatch
):
    # Missing record: no section After the run, no citation of 187 or 188, and no refusal.
    monkeypatch.setattr(rp, "after_run_entries", lambda root=rp.REPO: [])
    monkeypatch.setattr(rp, "after_run_rebuild", lambda freeze, rev: True)
    (tmp_path / "freeze.json").write_text(json.dumps(_finished_freeze()))
    text = rp.PROTOCOL.read_text(encoding="utf-8")
    html = rp.render([_section("a")], {"freeze": _finished_freeze()}, tmp_path, text)
    assert "<section id=changed>" in html and "id=after-run" not in html
    assert not {187, 188} & set(rp.cited_entries(html))
    rp.check_citations(html, rp.log_entries())
    assert not {187, 188} & set(rp.cited_entries(" ".join(rp.changes_after_run())))
    assert "two added tables and this added section;" in html


def test_the_changed_section_follows_the_opening_and_precedes_every_study(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "after_run_rebuild", lambda freeze, rev: True)
    (tmp_path / "freeze.json").write_text(json.dumps(_finished_freeze()))
    text = rp.PROTOCOL.read_text(encoding="utf-8")
    html = rp.render([_section("a")], {"freeze": _finished_freeze()}, tmp_path, text)
    changed = html.index("<section id=changed>")
    assert html.index("<h3>Evidence labels</h3>") < html.index("aria-label='Contents'") < changed
    assert changed < html.index("<section id='exp-a'")
    assert "<li><a href='#changed'>Changed after the run</a></li>" in html
    assert html.index("<section id=after-run>") > html.index("<section id=deviations>")
    assert "Original report SHA-256" in html
    monkeypatch.setattr(rp, "after_run_rebuild", lambda freeze, rev: False)
    html = rp.render([_section("a")], {"freeze": _finished_freeze()}, tmp_path, text)
    assert "id=changed" not in html and "Original report SHA-256" not in html


def test_the_original_report_hash_comes_from_the_file_the_frozen_commit_wrote_or_the_record(
    tmp_path, monkeypatch
):
    page = f"<dl><dt>Report commit</dt><dd>{COMMIT}</dd></dl>"
    (tmp_path / "report.html").write_text(page, encoding="utf-8")
    sha = hashlib.sha256(page.encode()).hexdigest()
    monkeypatch.setattr(rp, "report_history", lambda root=rp.REPO: None)
    got, where = rp.original_report(tmp_path, {"git_revision": COMMIT})
    assert got == sha and where.startswith(
        "computed when this page was built from runs/program/report.html, then the file the "
        "frozen commit wrote"
    )
    rec = {
        "schema": rp.REPORT_HISTORY_SCHEMA,
        "original_sha256": "c" * 64,
        "built_at_commit": COMMIT,
    }
    monkeypatch.setattr(rp, "report_history", lambda root=rp.REPO: rec)
    # A later build in its place: the record decides.
    (tmp_path / "report.html").write_text(page.replace(COMMIT, LATER), encoding="utf-8")
    got, where = rp.original_report(tmp_path, {"git_revision": COMMIT})
    assert got == "c" * 64 and where.startswith(f"from the record in {rp.REPORT_HISTORY}")
    # A record of another commit says nothing about this freeze.
    assert rp.original_report(tmp_path, {"git_revision": "d" * 40})[0] is None


def test_the_tracked_record_names_the_registered_runs_original_report():
    rec = rp.report_history()
    assert rec["original_sha256"] == (
        "b891b31132e96d2f95615cf3b50c5e87446788aff814171ee6892c3eec29fc9b"
    )
    assert rec["built_at_commit"] == "f2dc4e1846eab4e963fa8e7054e484e063ef29e9"


# ---------------------------------------------------------------------------- Experiment B


def test_b_states_its_design_limitation_beside_the_verdict_in_the_opening_and_at_table_b2():
    block = rp.b_design_block()
    assert block.heading == "Design limitation found after the run"
    assert f"<strong>{htmllib.escape(rp.B_DESIGN_LIMIT)}</strong>" in block.html
    assert rp.B_DESIGN_LIMIT.startswith(
        "We found after the run that the registered design made the primary hypothesis "
        "effectively unattainable."
    )
    short = rp._limit_short(_section("b"))
    assert short.startswith(rp.B_DESIGN_LIMIT_SHORT + " (entry 188). ")
    assert "627 of 640" in short
    assert rp._limit_short(_section("b", "incomplete")) == rp.LIMIT_SHORT["b"]
    cells = [
        {
            "policy": "trust",
            "workload": "light",
            "relay": "reserved",
            "deadline_mode": "fixed",
            "gap_minutes": "0",
            "successes": "200",
            "trials": "640",
            "clears_95": "no",
        }
    ]
    assert rp.b_design_notes(cells, gap0=True)[0].startswith(rp.B_GAP0_DESIGN)
    assert not any(rp.B_GAP0_DESIGN in n for n in rp.b_design_notes(cells))


def test_b_summaries_of_the_hypothesis_need_both_comparators_in_the_same_regime():
    q = rp.QUESTION_SHORT["b"]
    assert "longer range than both trust and ordinary querying in the same fixed-deadline" in q
    assert "trust or ordinary querying" not in q


def test_b_says_it_keeps_no_traces_and_counts_rows_with_a_violation(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        '{"hard_violations": 0, "invariant_failures": []}\n'
        '{"hard_violations": 0, "invariant_failures": []}\n'
    )
    note = rp.b_trace_note(rows)
    assert note.startswith("B keeps no traces: section 3 asks for none, and no hard violation")
    assert "0 in all 2 rows" in note
    rows.write_text('{"hard_violations": 2}\n{"hard_violations": 0}\n')
    assert "1 of its 2 rows record a hard violation" in rp.b_trace_note(rows)
    assert rp.b_trace_note(tmp_path / "none.jsonl") == ""


# --------------------------------------------------------------------------------- threads


def test_thread_sums_claim_no_compliance_for_a_layout_entry_187_did_not_count():
    steps = [
        {"name": "a", "threads": 20, "exit": 0},
        {"name": "c", "threads": 12, "exit": 0},
        {"name": "d", "threads": 7, "exit": 0},
    ]
    sums = rp.literal_thread_sums(steps)
    assert sums == {"a": 20, "c": 36, "d": None}
    text = rp.thread_sums_statement(sums, 20)
    assert "the configured threads were about 36 for C, above the 20-thread ceiling" in text
    assert "20 for A was within it" in text
    assert "no such sum was established for D, so no compliance with the ceiling is claimed" in text
    note = rp.thread_note(20, "", sums)
    assert "about 36 for C" in note and "Every study" not in note


# ------------------------------------------------------------------------------ the rest


def test_the_exp_column_note_says_what_the_column_shows_and_the_glossary_names_later_entries():
    # Only sections 2 to 7 name an experiment; an entry naming none of them shows all.
    assert rp._entry_experiments("§§1,4,5,7,8,11") == "C, D, F"
    assert rp._entry_experiments("§§1,8") == "all"
    assert "an entry that names none of these shows all" in rp.EXP_COLUMN_NOTE
    assert "other sections count for all" not in rp.EXP_COLUMN_NOTE
    entry = dict(rp.GLOSSARY)["ruling, amendment, entry"]
    assert "given apart under After the run and do not precede the held-out results" in entry


def test_entry_183s_home_spellings_are_given_in_words_and_pass_the_release_check():
    none = f_seal.Markers([], [], [], [])
    e183 = next(e for e in rp.deviation_entries() if e[0] == "183")
    assert f_seal.remaining(e183[2].encode(), "report.html", none)
    cell = htmllib.escape(rp.inline_md_plain(rp.home_spellings_in_words(e183[2])))
    assert f_seal.remaining(cell.encode(), "report.html", none) == []
    assert "a path written from the home directory (tilde or HOME variable form)" in cell
    assert rp.home_spellings_in_words("no spelling here") == "no spelling here"


def test_a_shows_the_registered_pairs_table_a1_leaves_out():
    s = {
        "rstar": "edf_pull",
        "policies": [
            {"spec": "local_only", "name": "local_only"},
            {"spec": "static_split", "name": "static_split"},
            {"spec": "g", "name": "greedy_pull"},
            {"spec": "e", "name": "earliest_delivery"},
            {"spec": "r[x=1]", "name": "resource_aware(E4,T4)"},
            {"spec": "edf_pull", "name": "edf_pull"},
        ],
        "pairwise_adjusted": [
            {"policy": "local_only", "baseline": "static_split"},
            {"policy": "g", "baseline": "edf_pull"},
            {
                "policy": "g",
                "baseline": "e",
                "estimate_pp": 7.5,
                "lower_pp": 6.0,
                "upper_pp": 9.0,
                "parents": 64,
            },
            {
                "policy": "e",
                "baseline": "r[x=1]",
                "estimate_pp": -2.0,
                "lower_pp": -2.5,
                "upper_pp": -1.5,
                "parents": 64,
            },
        ],
    }
    assert rp.a_other_pairs(s) == [
        ["greedy_pull − earliest_delivery", "+7.50 [+6.00, +9.00]", "64"],
        ["earliest_delivery − resource_aware(E4,T4)", "-2.00 [-2.50, -1.50]", "64"],
    ]
    # The caption names the registered comparator, and says the pairs decide nothing only when
    # no rule was eligible.
    none = {"qualification": {"best_eligible": None, "qualifying": []}}
    cap = rp.a_other_pairs_caption(3, "eval", none)
    assert cap.startswith("The three registered pairwise comparisons")
    assert "highest-mean eligible rule" in cap and "best qualifying" not in cap
    some = {"qualification": {"best_eligible": "g", "qualifying": ["g"]}}
    assert "decide nothing" not in rp.a_other_pairs_caption(3, "eval", some)
    assert "decide nothing" not in rp.a_other_pairs_caption(3, "eval", {})


def test_resource_evidence_marks_d_inference_measured_and_energy_unavailable(tmp_path):
    rep = {
        "runs": [
            {"method": "IPPO", "inference_s": 30.0, "decisions": 1_000_000},
            {"method": "IPPO", "inference_s": 31.0, "decisions": 1_000_000},
            {"method": "IPPO", "inference_s": 99.0, "decisions": 1_000_000, "restarts": 1},
        ]
    }
    assert rp.d_inference_per_decision(rep) == [("IPPO", 30.0, 31.0, 2)]
    path = tmp_path / "d" / "eval" / "pilot" / "report" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rep))
    rows = rp.resource_evidence_rows(tmp_path)
    assert [r[0] for r in rows] == [f"Experiment {x.upper()}" for x in rp.LETTERS]
    assert rows[3][1].startswith(
        "measured: IPPO 30.0 to 31.0 µs (2 runs) per submitted training decision"
    )
    others = [r[1] for r in rows if r[0] != "Experiment D"]
    assert all(x.startswith(("unavailable: ", "not applicable: ")) for x in others)
    assert all(r[2] == rp.RESOURCE_ENERGY for r in rows)
    assert rp.resource_evidence_rows(tmp_path / "none")[3][1].startswith("unavailable: ")
    note = rp.resource_evidence_html(tmp_path)
    assert "computed after the run" in note and "a post-run diagnostic" in note


def test_c_says_what_r_star_age_is_and_how_contrast_1_shrinks_at_equal_job_values():
    assert "R* (the strongest rule of A's development run) with a tuned" in rp.setup_c()
    a = {
        "contrasts": {"c1_full_minus_rule": {"estimate": 1.72, "lower": 1.4, "upper": 2.0}},
        "contrasts_equal_value": {"c1_full_minus_rule_equal": {"estimate": 0.1}},
    }
    assert rp.c_c1_equal_value(a, ["1"]) == (
        " Contrast 1 keeps its sign but shrinks from +1.72 to +0.10 points at equal job values; "
        "its size reflects the focal job's 25% value (the declared stress treatment), not "
        "ordinary equal-value service."
    )
    assert rp.c_c1_equal_value(a, []) == ""


def test_f_states_its_tie_order_the_regeneration_the_dry_run_record_and_what_is_sealed(
    tmp_path,
):
    text = rp.setup_f()
    assert "The label is the rule's own choice when it is outcome-optimal (R*, or R*age" in text
    assert "the fewest nominal input bytes, then the lowest menu index" in text
    assert rp.f_check_words("regeneration_1pct_passed") == (
        "a nominal 1% parent-cluster regeneration (entry 130) reproduces the rows"
    )
    unverified = (
        "weighted 20 versus fresh-process 10+10 exact resume on the frozen rows (dryrun.json)"
    )
    freeze = {"rental": {"unverified": [unverified]}}
    assert rp.f_dryrun_note(tmp_path, freeze) == ()
    (tmp_path / "dryrun.json").write_text("{}")
    (note,) = rp.f_dryrun_note(tmp_path, freeze)
    assert "still lists that check under rental.unverified" in note
    assert "comes from dryrun.json, which is held back" in note
    for x in ("Rejection counts by reason", "The duplicate audit (leakage check 6)"):
        assert x in rp.F_SEALED_EXTRA
    assert any(x.startswith("Held back rather than sealed") for x in rp.F_SEALED_EXTRA)


def test_the_placement_screen_is_named_as_run_separately_with_its_record(tmp_path):
    assert rp.placement_separate(None, tmp_path) == ""
    (tmp_path / "docs").mkdir()
    (tmp_path / rp.PLACEMENT_RECORD).write_text("x")
    assert rp.placement_separate(None, tmp_path) == rp.PLACEMENT_SEPARATE
    assert rp.placement_separate({"schema": "other"}, tmp_path) == ""
    html = rp._placement_section({})
    assert "<strong>Run separately:</strong>" in html and "Not run" not in html
    assert rp.PLACEMENT_RECORD in html and "its stop rule fired" in html
