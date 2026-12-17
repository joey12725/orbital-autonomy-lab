"""The program evidence report (oal.program.report). Every row here is a synthetic test
fixture; none is a result."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_program_b_gaps import full_matrix

from oal.program import Study
from oal.program import report as rp
from oal.program.b_gaps import report as b_report

FIXTURE = "synthetic test fixture, not a result"


def _text(html: str) -> str:
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", " ", html, flags=re.DOTALL)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


def _sections(html: str) -> dict[str, str]:
    out = {}
    for m in re.finditer(r"<section id='exp-([a-f])'.*?</section>", html, flags=re.DOTALL):
        out[m.group(1)] = m.group(0)
    return out


def _first_line(section: str) -> str:
    m = re.search(r"<p class=first>(.*?)</p>", section, flags=re.DOTALL)
    assert m, "every experiment section opens with its status line"
    return _text(m.group(1)).strip()


def _self_contained(html: str) -> None:
    assert "<script" not in html
    assert not re.search(r"\b(?:src|href)\s*=\s*[\"']?(?:https?:)?//", html)
    assert "@import" not in html and "url(" not in html
    assert set(re.findall(r"https?://[^\"' )]+", html)) <= {"http://www.w3.org/2000/svg"}


def _b_fixture(runs: Path, split: str, seeds) -> Path:
    d = runs / "b" / split
    d.mkdir(parents=True, exist_ok=True)
    rows = full_matrix(seeds, split=split)
    for r in rows:
        r["evidence"] = FIXTURE
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    b_report(d / "rows.jsonl", d / "report", allow_incomplete=True)
    return d


def test_the_shims_implement_the_study_interface():
    for letter in rp.LETTERS:
        assert isinstance(rp.study_for(letter), Study), letter


def test_renders_with_every_experiment_not_run(tmp_path):
    html, sections = rp.build_report(tmp_path, tmp_path / "report.html")
    assert (tmp_path / "report.html").read_text() == html
    assert [s.status.state for s in sections] == ["not_run"] * 6
    secs = _sections(html)
    assert list(secs) == list("abcdef")  # protocol order
    for letter, sec in secs.items():
        assert _first_line(sec).startswith("Not run:"), letter
        assert "No confirmatory verdict." in sec
        outcomes = re.findall(r"Result: <strong>(.*?)</strong>", sec)
        assert outcomes and set(outcomes) == {rp.NOT_AVAILABLE}, letter
        assert "What it cannot establish" in sec
    text = _text(html)
    for label in rp.EVIDENCE_TEXT:
        assert f"ev-{label}" in html
    assert "Freeze manifest SHA-256 none" in text
    assert "Everything not run" in text and "Deviation log" in text
    assert "Engineering measurements" in text
    _self_contained(html)
    # light and dark, phone width, tabular numerals: the shared stylesheet
    assert "prefers-color-scheme:dark" in html and "width=device-width" in html
    assert "tabular-nums" in html


def test_renders_synthetic_development_rows_for_one_experiment(tmp_path):
    _b_fixture(tmp_path, "dev", range(200000, 200003))
    html, sections = rp.build_report(tmp_path)
    state = {s.letter: s.status.state for s in sections}
    assert state == {
        "a": "not_run",
        "b": "development",
        "c": "not_run",
        "d": "not_run",
        "e": "not_run",
        "f": "not_run",
    }
    b = _sections(html)["b"]
    assert _first_line(b).startswith("Development only:")
    assert "No confirmatory verdict." in b
    assert set(re.findall(r"Result: <strong>(.*?)</strong>", b)) == {rp.NOT_AVAILABLE}
    assert "Development diagnostics" in b and "<svg" in b and "<table" in b
    assert "not evidence for any pre-registered decision" in b
    _self_contained(html)


def test_held_out_rows_without_entry_gates_are_not_run(tmp_path):
    _b_fixture(tmp_path, "eval", range(210000, 210002))
    html, sections = rp.build_report(tmp_path)
    b = next(s for s in sections if s.letter == "b")
    assert b.status.state == "not_run" and "gate" in b.status.reason
    assert _first_line(_sections(html)["b"]).startswith("Not run:")
    assert {c.outcome for c in b.claims} == {rp.NOT_AVAILABLE}


def test_held_out_rows_from_another_commit_carry_no_verdict(tmp_path):
    d = _b_fixture(tmp_path, "eval", range(210000, 210002))
    (d / "COMMIT").write_text("commit " + "1" * 40 + "\n")
    frozen = {"mode": "eval", "frozen": True, "work_tree_clean": True, "fingerprint": "f" * 64}
    frozen |= {"native_module_sha256": "9" * 64, "binaries_sha256": PRODUCTION_BINARIES}
    (tmp_path / "freeze.json").write_text(json.dumps({"git_revision": "2" * 40, **frozen}))
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    bound = {"complete": True, "freeze_fingerprint": "f" * 64, "native_module_sha256": "9" * 64}
    (tmp_path / "gates.json").write_text(
        json.dumps({"git_revision": "2" * 40, "gates": gates, **bound})
    )
    _, sections = rp.build_report(tmp_path)
    b = next(s for s in sections if s.letter == "b")
    assert b.status.state == "incomplete"
    assert "mixed provenance" in b.status.qualifiers
    assert {c.outcome for c in b.claims} == {rp.NOT_AVAILABLE}


@pytest.mark.parametrize(
    "row",
    [
        {"backend": "mock", "seed": 1},
        {"evidence": "mock", "seed": 1},
        {"is_mock": True, "seed": 1, "note": "mock"},
    ],
)
def test_refuses_mock_rows(tmp_path, row, capsys):
    d = tmp_path / "a" / "dev"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text(json.dumps({"seed": 0}) + "\n" + json.dumps(row) + "\n")
    with pytest.raises(rp.MockRowsError, match="rows.jsonl:2"):
        rp.build_report(tmp_path)
    out = tmp_path / "r.html"
    assert rp.main(["--runs", str(tmp_path), "--out", str(out)]) == 2
    assert not out.exists()
    assert "report refused" in capsys.readouterr().err


def test_a_row_that_only_mentions_mock_is_not_refused(tmp_path):
    d = tmp_path / "c" / "dev"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text(json.dumps({"note": "compared with the mock", "seed": 1}) + "\n")
    assert rp.check_run_dir(d) == 1


def test_mock_run_manifest_is_refused(tmp_path):
    d = tmp_path / "e" / "dev"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"backend": "mock"}))
    with pytest.raises(rp.MockRowsError, match="manifest"):
        rp.check_run_dir(d)


def test_parses_the_protocol_deviation_log_as_committed():
    log = rp.parse_deviation_log(rp.PROTOCOL.read_text())
    assert log.preamble.startswith("Entries are appended in order")
    if not log.rows:
        assert any("amendments.md" in p for p in log.paragraphs)


AMENDED = """# Protocol

## 11. Something else

text

## 12. Deviation log

Entries are appended in order. Each names the section it departs from.

| # | Section | Registered → implementation and reason | Effect on claims | Class |
|---|---|---|---|---|
| D1 | §1.3 | Seeds moved to `seeds.toml`; **same** ranges | None | A |
| D2† | §6 | E arms *reduced* \\(n = 64\\) | Pilot only | R |

## 13. Appendix

not part of the log
"""


def test_parses_an_appended_deviation_table(tmp_path):
    log = rp.parse_deviation_log(AMENDED)
    assert log.header == (
        "#",
        "Section",
        "Registered → implementation and reason",
        "Effect on claims",
        "Class",
    )
    assert [r[0] for r in log.rows] == ["D1", "D2†"]
    assert log.rows[1][4] == "R"
    assert not log.paragraphs
    html = rp._deviation_section(log)
    assert "<code>seeds.toml</code>" in html and "<strong>same</strong>" in html
    assert "<em>reduced</em>" in html and "n = 64" in html
    assert "Appendix" not in html
    with pytest.raises(ValueError, match="section 12"):
        rp.parse_deviation_log("# no log here\n")


def test_protocol_sections_give_question_and_limits_for_every_experiment():
    secs = rp.protocol_sections(rp.PROTOCOL.read_text())
    assert sorted(secs) == list("abcdef")
    assert [secs[x].number for x in "abcdef"] == [2, 3, 4, 5, 6, 7]
    for s in secs.values():
        assert s.question and s.cannot


def test_external_fragments_are_refused():
    bad = rp.Fragment("figure", "<svg><image href='https://x/y.png'/></svg>", "c", "simulated")
    with pytest.raises(ValueError, match="external"):
        rp._check_fragment(bad)


def test_every_present_experiment_module_is_adapted_by_a_shim_over_its_real_functions():
    """A to F are in one tree: each is read through a shim over its own module's outputs."""
    kinds = {x: type(rp.study_for(x)).__name__ for x in rp.LETTERS}
    assert kinds == {
        "a": "AStudy",
        "b": "BStudy",
        "c": "CStudy",
        "d": "DStudy",
        "e": "EStudy",
        "f": "FStudy",
    }
    c = rp.study_for("c").status(Path("/nonexistent/c/eval"))
    assert c.state == "not_run" and c.reason == "no rows"


def _c_fixture(d: Path, study_status: str, parents: int) -> dict:
    """A C run directory as c_judgment writes it (synthetic: every number is a fixture)."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "eval_rows.jsonl").write_text(json.dumps({"parent": 300000, "evidence": FIXTURE}) + "\n")
    a = {
        "schema": "oal.program.c/1",
        "split": d.name,
        "label": FIXTURE,
        "parents": parents,
        "study_status": study_status,
        "corpus_blockers": (
            ["rankers not trained on the frozen, audited Experiment F corpus"]
            if study_status == "pilot"
            else []
        ),
        "policies": {"rstar_age": {"weighted_mean": 0.5, "uniform_mean": 0.5}},
        "contrasts": {"c1_full_minus_rule_weighted": {"estimate": 1.0, "lower": 0.5, "upper": 1.5}},
        "exclusion_rule": {"c1_reading": FIXTURE},
        "verdict": "five-point gain not excluded",
        "eval_rows_sha256": rp.sha256_file(d / "eval_rows.jsonl"),
        "projection": {
            "cpu_s_per_episode": 0.001,
            "episode_runs_full": 102400,
            "episode_runs_fixed": 20480,
            "episode_runs_per_eval_parent": 80,
            "training_s_full_serial": 300.0,
        },
    }
    (d / "analysis.json").write_text(json.dumps(a))
    return a


def test_c_is_development_or_a_pilot_until_trained_on_the_frozen_f_corpus(tmp_path):
    """C's shim reads c_judgment's analysis: development parents are development only; a
    held-out pilot is incomplete with no verdict; an analysis that does not match its rows is
    stale; only a scored full run is complete."""
    st = rp.CStudy("")
    dev = st.status(tmp_path / "dev")
    assert dev.state == "not_run"
    _c_fixture(tmp_path / "dev", "pilot", 128)
    dev = st.status(tmp_path / "dev")
    assert dev.state == "development" and "pilot" in dev.qualifiers
    assert st.cost(tmp_path / "dev")["seconds_per_unit"] > 0
    assert st.tables(tmp_path / "dev")[0].evidence == "pilot"
    _c_fixture(tmp_path / "eval", "pilot", 1024)
    ev = st.status(tmp_path / "eval")
    assert ev.state == "incomplete" and "pilot" in ev.qualifiers and "F corpus" in ev.reason
    assert {c.outcome for c in st.claims(tmp_path / "eval")} == {rp.NOT_AVAILABLE}
    (tmp_path / "eval" / "eval_rows.jsonl").write_text("{}\n")
    assert "stale" in st.status(tmp_path / "eval").qualifiers
    _c_fixture(tmp_path / "eval", "scored", 1024)
    assert st.status(tmp_path / "eval").state == "complete"
    assert st.claims(tmp_path / "eval")[0].outcome == "five-point gain not excluded"


def test_an_e_analysis_from_before_amendment_7_is_stale_not_development(tmp_path):
    d = tmp_path / "e" / "dev"
    d.mkdir(parents=True)
    fp = {"schema": "oal.program.e.row/3", "revision": "abc", "tree_dirty": False, "binary": "b"}
    row = {"seed": 500000, "arm": "E1-nominal-1.00", "split_share": 0.5, "fingerprint": fp}
    (d / "rows.jsonl").write_text(json.dumps({**row, "evidence": FIXTURE}) + "\n")
    run = {"split": "dev", "fingerprint": fp, "seeds": [500000], "arms": ["E1-nominal-1.00"]}
    (d / "run.json").write_text(json.dumps(run))
    (d / "analysis.json").write_text(json.dumps({"all_parents": {}, "confirmatory": {}}))
    st = rp.EStudy("").status(d)
    assert st.state == "incomplete" and "stale" in st.qualifiers


def test_f_freeze_report_shows_pass_fail_only_and_is_development(tmp_path):
    """Ruling C: the report shows pass or fail and the fixed threshold only, on every profile;
    a gate value or a count in the record (here injected) never reaches the page, and an
    unmet quota is named by its cell, never by how many rows are missing."""
    from oal.program import f_audit

    d = tmp_path / "f" / "dev"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text(json.dumps({"evidence": FIXTURE}) + "\n")
    gates = {"test_decisive": {"min": 150, "pass": False, "value": 58}}
    freeze = {
        "schema": f_audit.FREEZE_SCHEMA,
        "status": "development",
        "profile": "development",
        "tier": "smoke",
        "quotas_met": {"all": False, "cells": {"train/A1": True, "train/judgment": False}},
        "shortfall": {"train/judgment": {"quota": 32, "accepted": 0, "missing": 32}},
        "rental": {
            "decision": "no-go",
            "corpus_gates": {"checks": gates, "pass": False},
            "conditions": {"production_status_frozen": False},
            "unverified": ["token fit"],
        },
        "cost_measured": {"corpus_wall_s": 12.5, "audit_wall_s": 3.0},
    }
    (d / "freeze.json").write_text(json.dumps(freeze))
    s = rp.FStudy("")
    st = s.status(d)
    assert st.state == "development"
    assert st.qualifiers == ("quota not met: train/judgment",)
    assert st.counts == {}
    (t,) = s.tables(d)
    assert "test_decisive" in t.html and "150" in t.html and "no-go" in t.caption
    assert "58" not in t.html and "32" not in t.html + " ".join(st.qualifiers)
    # Quotas not met: no cost is derived (a rate over accepted decisions would release a
    # sealed count; one over planned decisions would be wrong).
    assert s.cost(d) is None
    # An older schema is no freeze at all.
    (d / "freeze.json").write_text(json.dumps(freeze | {"schema": "oal.f.freeze/2"}))
    st = s.status(d)
    assert st.state == "incomplete" and "freeze/3" in st.reason and s.tables(d) == []


# ---------------------------------------------------------------------------------------------
# The plan and the report read what the real writers write (a_rules, b_gaps, e_mission), and an
# evaluation verdict needs a frozen freeze and analyses bound to their rows and that freeze.
# Every row and cost below is a synthetic fixture, written through the real writers.

REV = "c" * 40
FP = "f" * 64
# The binary hashes freeze.sh records (fixtures). The `oal` hash is the build the synthetic A
# rows carry (test_program_a.BUILD), so the one_build gate finds it held by the record.
PRODUCTION_BINARIES = {"oal": "b" * 64, "oal-mission": "d" * 64, "oal-judgment": "e" * 64}
GATES_ALL = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")


def _a_eval_family_hashes() -> dict:
    """The frozen Experiment A evaluation family files, hashed as build_record hashes them."""
    from oal.program import a_rules
    from oal.program import freeze as fz

    out: dict[str, str] = {}
    for f in a_rules.FAMILIES:
        rel = f"{a_rules.FAMILY_DIRS['evaluation']}/{a_rules.FAMILY_FILE[f]}"
        out.update(fz.tree_hash(a_rules.REPO, rel))
    return out


def _record(frozen: bool = True, fingerprint: str = FP, mode: str = "eval") -> dict:
    """A program freeze record as oal.program.freeze.build_record writes it (the hashes of
    the build are fixtures; the analysis code digest is this tree's own)."""
    from oal.program import freeze as fz
    from oal.program import seeds

    return {
        "schema": fz.SCHEMA,
        "mode": mode,
        "frozen": frozen and mode == "eval",
        "work_tree_clean": frozen,
        "dirty_paths": [] if frozen else [" M scenarios/notes.txt"],
        "git_revision": REV,
        "native_module_sha256": "9" * 64,
        "binaries_sha256": PRODUCTION_BINARIES,
        "fingerprint": fingerprint,
        "analysis_code_digest": fz.analysis_code_digest(),
        "frozen_files": _a_eval_family_hashes(),
        "seed_registry_sha256": seeds.REVIEWED_SHA256,
        "machine": {"platform": FIXTURE},
        "created_utc": "2026-12-14T19:30:00Z",
        "resumes": [],
    }


def _bind(runs: Path, letter: str, frozen: bool = True) -> Path:
    """What program_freeze does before a runner writes a row, and the gates on that commit."""
    from oal.program import freeze as fz

    d = runs / letter / "eval"
    rec = _record(frozen)
    fz.bind_run(runs, rec, letter, d)
    gates = {g: {"status": "passed"} for g in GATES_ALL}
    bound = {
        "complete": True,
        "freeze_fingerprint": rec["fingerprint"],
        "native_module_sha256": rec["native_module_sha256"],
    }
    (runs / "gates.json").write_text(json.dumps({"git_revision": REV, "gates": gates, **bound}))
    return d


def _a_analyse(run_dir: Path, seeds, manifest: dict | None = None) -> None:
    """Experiment A rows and their analysis through `python -m oal.program.a_rules analyse`.

    An evaluation directory gets everything A's verdict gates read (test_program_a's
    evaluation fixture): the frozen choice tuned on every development parent with its sizing,
    the sweep's run manifest naming the frozen evaluation family files, and ``--freeze`` with
    the record that ``_bind`` wrote (which holds the rows' build and those files' hashes)."""
    from test_program_a import POLICIES, evaluation_fixture, rstar_doc, six_effects, synthetic_rows

    from oal.program import a_rules

    run_dir.mkdir(parents=True, exist_ok=True)
    extra: list[str] = []
    if run_dir.name == "eval":
        fx = evaluation_fixture(n_eval=len(seeds))
        assert sorted({r["seed"] for r in fx["rows"]}) == list(seeds)
        rows, doc = fx["rows"], fx["rstar_doc"]
        manifest = {**fx["run_manifest"], **(manifest or {})}
        extra = ["--freeze", str(run_dir.parent.parent / "freeze.json")]
    else:
        ra = a_rules.grid_specs(POLICIES)[-1][2]
        rows = synthetic_rows(list(seeds), six_effects(ra), noise=0.01)
        doc = rstar_doc(ra)
    (run_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rs = run_dir / "rstar.fixture.json"
    rs.write_text(json.dumps(doc))
    args = ["analyse", "--rows", str(run_dir / "rows.jsonl"), "--rstar", str(rs)]
    args += ["--out", str(run_dir / "analysis"), "--resamples", "300", *extra]
    if manifest is not None:
        (run_dir / "rows.jsonl.run.json").write_text(json.dumps(manifest))
        args += ["--run-manifest", str(run_dir / "rows.jsonl.run.json")]
    assert a_rules.main(args) == 0


@pytest.fixture
def a_eval_namespace(monkeypatch):
    """The A evaluation namespace shrunk to 40 parents, so that a synthetic matrix is complete."""
    import copy

    from oal.program import a_rules

    reg = copy.deepcopy(a_rules.seedreg.load())
    ns = next(e for e in reg["namespace"] if e["name"] == "split_eval")
    ns["stop"] = ns["start"] + 40
    monkeypatch.setattr(a_rules.seedreg, "load", lambda: reg)
    return range(ns["start"], ns["stop"])


def _section(runs: Path, letter: str) -> tuple[str, rp.Section]:
    html, sections = rp.build_report(runs)
    return html, next(s for s in sections if s.letter == letter)


def test_a_frozen_evaluation_run_of_bound_rows_gives_the_verdict(tmp_path, a_eval_namespace):
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    html, a = _section(runs, "a")
    assert a.status.state == "complete", a.status
    assert a.claims[0].outcome.startswith("supported: ")
    assert "frozen; mode eval" in _text(html) and "NOT FROZEN" not in html


def test_an_unfrozen_evaluation_freeze_gives_no_verdict(tmp_path, a_eval_namespace):
    """OAL_ALLOW_DIRTY=1 writes frozen: false; the report must say so and refuse."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a", frozen=False), a_eval_namespace)
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and "unverified" in a.status.qualifiers
    assert "not frozen" in a.status.reason
    assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}
    text = _text(html)
    assert "NOT FROZEN" in text and "work tree clean False" in text
    assert "no confirmatory verdict from any study" in text


def test_a_freeze_that_is_not_a_production_freeze_gives_no_verdict(tmp_path, a_eval_namespace):
    """A clean evaluation freeze written without the native module or the binaries the runners
    used (not by freeze.sh) is not a production freeze: no confirmatory verdict from it."""
    runs = tmp_path / "program"
    d = _bind(runs, "a")
    _a_analyse(d, a_eval_namespace)
    good = json.loads((runs / "freeze.json").read_text())
    for key, value in (
        ("binaries_sha256", {}),
        ("binaries_sha256", {"oal": "a" * 64}),
        ("native_module_sha256", None),
    ):
        (runs / "freeze.json").write_text(json.dumps({**good, key: value}))
        html, a = _section(runs, "a")
        assert a.status.state == "incomplete" and "not a production freeze" in a.status.reason
        assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}
        assert "NOT FROZEN" in _text(html)
    (runs / "freeze.json").write_text(json.dumps(good))
    assert _section(runs, "a")[1].status.state == "complete"


def test_a_dirty_resume_of_a_frozen_run_gives_no_verdict(tmp_path, a_eval_namespace):
    """The fingerprint does not cover the dirty state, so a dirty resume keeps it;
    it must unfreeze the record and the run's binding."""
    from oal.program import freeze as fz

    runs = tmp_path / "program"
    d = _bind(runs, "a")
    assert fz.bind_run(runs, _record(frozen=False), "a", d)[1] == "resumed"
    _a_analyse(d, a_eval_namespace)
    record = json.loads((runs / "freeze.json").read_text())
    assert record["frozen"] is False and record["resumes"][-1]["dirty_paths"]
    assert fz.binding(d)["frozen"] is False
    _, a = _section(runs, "a")
    assert a.status.state == "incomplete" and {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}


def test_an_evaluation_run_that_records_no_commit_gives_no_verdict(tmp_path, a_eval_namespace):
    """A run directory with no revision cannot be proven from its files."""
    runs = tmp_path / "program"
    d = _bind(runs, "a")
    b = json.loads((d / "freeze-binding.json").read_text())
    del b["git_revision"]
    (d / "freeze-binding.json").write_text(json.dumps(b))
    _a_analyse(d, a_eval_namespace)
    _, a = _section(runs, "a")
    assert a.status.state == "incomplete" and a.status.reason == "the run records no commit"
    assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}


def test_an_a_summary_not_bound_to_its_rows_and_freeze_gives_no_verdict(tmp_path, a_eval_namespace):
    """A summary without the rows digest or the freeze fingerprint is unverified;
    one computed from other rows, or under another freeze, is stale."""
    runs = tmp_path / "program"
    d = _bind(runs, "a")
    _a_analyse(d, a_eval_namespace)
    path = d / "analysis" / "summary.json"
    good = json.loads(path.read_text())
    assert good["rows_sha256"] and good["freeze_fingerprint"] == FP
    for key, value, qualifier in (
        ("rows_sha256", None, "unverified"),
        ("freeze_fingerprint", None, "unverified"),
        ("analysis_code_digest", None, "unverified"),
        ("rows_sha256", "0" * 64, "stale"),
        ("freeze_fingerprint", "e" * 64, "stale"),
        ("analysis_code_digest", "0" * 64, "stale"),
    ):
        path.write_text(json.dumps({**good, key: value}))
        _, a = _section(runs, "a")
        assert a.status.state == "incomplete" and qualifier in a.status.qualifiers, (key, a.status)
        assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}


def test_b_rows_rewritten_after_the_analysis_are_stale(tmp_path):
    """The same number of rows with other content no longer passes as current."""
    from oal.program import freeze as fz

    runs = tmp_path / "program"
    fz.bind_run(runs, _record(mode="dev"), "b", runs / "b" / "dev")
    d = _b_fixture(runs, "dev", range(200000, 200003))
    s = json.loads((d / "report" / "summary.json").read_text())
    assert s["rows_sha256"] == rp.sha256_file(d / "rows.jsonl")
    assert s["freeze_fingerprint"] == FP and s["analysis_code_digest"]
    assert rp.BStudy("").status(d).state == "development"
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
    rows[0]["success"] = not rows[0]["success"]
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = rp.BStudy("").status(d)
    assert st.state == "incomplete" and st.qualifiers == ("stale",)


def _e_runs(runs: Path, *, bind: bool = True) -> tuple[Path, Path]:
    """E development (8 parents) and evaluation (64 parents) runs in oal-mission's layout, all
    arms converged, with a storage effect on the primary contrast; analysed by e_mission."""
    from test_program_e_mission import DEV, EVAL, _parents, _run, _write

    from oal.program import e_mission as em

    dev, ev = runs / "e" / "dev", runs / "e" / "eval"
    _write(dev, _parents(DEV, {"E1-nominal-1.25": 0.05}), _run("dev", DEV))
    if bind:
        _bind(runs, "e")
    _write(ev, _parents(EVAL, {"E1-nominal-1.25": 0.05}, split="eval"), _run("eval", EVAL))
    em.lock_mask(dev)  # ruling F: the eligibility mask is locked before evaluation
    em.analyse(ev, dev=dev, resamples=500)
    return dev, ev


def test_an_e_verdict_is_reported_and_stale_e_analyses_are_not(tmp_path):
    """A periodic verdict from the real e_mission analysis is printed as the
    verdict; an analysis of other rows (or other development rows) is stale."""
    runs = tmp_path / "program"
    dev, ev = _e_runs(runs)
    _, e = _section(runs, "e")
    assert e.status.state == "complete", e.status
    primary = e.claims[0]
    assert primary.outcome == "positive storage effect" and "n = 64" in primary.detail
    # Ruling F: the 24-cycle block carries the transient-state warning; it is service evidence
    # only with G5 passed (this fixture's gate record; test_program_e_mission covers a failed G5).
    caps = " ".join(f.caption for f in rp.EStudy("").tables(ev))
    assert "Transient-state warning" in caps and "service-evidence gate G5 passed" in caps

    rows = (ev / "rows.jsonl").read_text()
    lines = rows.splitlines()
    first = json.loads(lines[0])
    first["split_share"] = 0.0  # the rows were rewritten (a rerun) and the analysis was not
    (ev / "rows.jsonl").write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    _, e = _section(runs, "e")
    assert e.status.state == "incomplete" and "stale" in e.status.qualifiers
    assert {c.outcome for c in e.claims} == {rp.NOT_AVAILABLE}
    (ev / "rows.jsonl").write_text(rows)
    assert _section(runs, "e")[1].status.state == "complete"

    dev_rows = (dev / "rows.jsonl").read_text()
    (dev / "rows.jsonl").write_text(dev_rows + dev_rows.splitlines()[0] + "\n")
    _, e = _section(runs, "e")
    assert e.status.state == "incomplete" and "development rows" in e.status.reason


def test_e_opens_with_periodic_operation_not_demonstrated_and_shows_the_full_matrix(tmp_path):
    """Section 4 of the decision: with an all-false locked mask E opens with "Periodic
    operation was not demonstrated in development. All three periodic comparisons were
    ineligible before evaluation."; the glossary says "E1 after 24 scripted cycles"; the
    finite-duration block carries descriptive paired 95% intervals over every complete assigned
    pair and the transient-state warning; the full convergence matrix shows the criteria failed
    at cycles 22 to 24 and the first eligibility; and the report says that the 24 cycles are one
    carried history per arm and that failing the rule shows neither stationarity nor permanent
    non-convergence. A mask with an eligible contrast does not open with that sentence."""
    from test_program_e_mission import DEV, EVAL, _parents, _run, _write

    from oal.program import e_mission as em

    runs = tmp_path / "program"
    dev, ev = runs / "e" / "dev", runs / "e" / "eval"
    _write(dev, _parents(DEV, {}, bad={(DEV[0], "E1-nominal-1.00")}), _run("dev", DEV))
    _bind(runs, "e")
    _write(
        ev, _parents(EVAL, {}, bad={(EVAL[2], "E1-tight-0.75")}, split="eval"), _run("eval", EVAL)
    )
    assert not any(em.lock_mask(dev)["mask"].values())
    a = em.analyse(ev, dev=dev, resamples=500)
    assert em.mask_all_false(a)
    html, e = _section(runs, "e")
    sec = _sections(html)["e"]
    lead = em.PERIODIC_NOT_DEMONSTRATED
    assert lead in _text(sec)
    assert sec.index(lead) < sec.index("<p class=first>")  # E opens with it
    terms = " ".join(d for _, _, d in rp.TERMS) + " ".join(d for _, d in rp.GLOSSARY)
    assert "E1 after 24 scripted cycles" in terms and "E1 periodic operation" not in terms
    assert "E1 periodic operation" not in html
    assert em.ONE_HISTORY in e.notes and em.ONE_HISTORY in _text(sec)
    assert "one carried history per arm" in em.ONE_HISTORY
    assert "neither instability nor stationarity, nor permanent non-convergence" in em.ONE_HISTORY
    tables = rp.EStudy("").tables(ev)
    finite = next(f for f in tables if f.caption.startswith("Table E2"))
    assert (
        "descriptive paired-parent bootstrap intervals over every assigned parent with both arms "
        "complete" in finite.caption
    )
    assert "Transient-state warning" in finite.caption
    matrix = next(f for f in tables if f.caption.startswith("Table E4b"))
    # One row per parent, folded on screen and printed open (the same table twice).
    assert matrix.html.startswith("<details class=entries>")
    assert "<div class=print-only>" in matrix.html
    assert matrix.html.count("<tr>") == 2 * (len(EVAL) + 1)
    assert "converged (eligible from cycle 8)" in matrix.html
    assert "<td>C / C / C</td>" in matrix.html and "never eligible" not in matrix.html
    assert "cycles 22, 23 and 24" in matrix.caption and "C charge" in matrix.caption
    own = (ev / "report.html").read_text()
    assert lead in own and em.ONE_HISTORY in own
    # The opening's verdict for E is the adviser's lead, the same words E's own report opens with.
    assert rp.EStudy("").short_verdict(ev) == em.PERIODIC_SHORT
    assert own.index(em.PERIODIC_SHORT) < own.index("</header>")
    # An eligible contrast: no such opening.
    _write(dev, _parents(DEV, {}), _run("dev", DEV))
    (dev / em.MASK_FILE).unlink()
    em.lock_mask(dev)
    em.analyse(ev, dev=dev, resamples=500)
    html, e = _section(runs, "e")
    assert lead not in html and not e.opening


# Keys the plan and the report read from oal-mission's own output files.
OAL_MISSION_KEYS = ("thread_cpu_s", "solo_peak_rss_mib", "per_arm_peak_mib", "workers_admitted")


def test_the_plan_and_the_report_read_what_the_real_writers_write(tmp_path):
    """A, B and E development summaries written by a_rules, b_gaps and e_mission
    (from run manifests in the shapes `oal sweep`, `oal gaps run` and `oal-mission` write) are
    read by the plan and the report as measured costs, so reader and writer cannot drift."""
    from test_program_e_mission import DEV, _parents, _run, _write

    from oal.program import e_mission as em
    from oal.program import plan as pl

    mission = (rp.REPO / "crates/oal-cli/src/bin/oal-mission.rs").read_text()
    for key in OAL_MISSION_KEYS:
        assert f'"{key}"' in mission, key
    runs = tmp_path / "program"
    # A: `oal sweep` manifest (crates/oal-cli/src/sweep.rs), 12 development parents.
    sweep = {"throughput_measured": {"wall_s": 3.6}, "engine_runs": 9000, "workers": 8}
    _a_analyse(runs / "a" / "dev", range(10000, 10012), sweep)
    a_rows = sum(1 for _ in (runs / "a" / "dev" / "rows.jsonl").open())
    # B: `oal gaps run` manifest (crates/oal-cli/src/gaps.rs).
    b = runs / "b" / "dev"
    b.mkdir(parents=True)
    gaps = {"throughput_measured": {"cpu_s_per_episode": 0.004, "workers": 4, "wall_s": 2.0}}
    (b / "rows.jsonl.run.json").write_text(json.dumps(gaps))
    rows = full_matrix(range(200000, 200003), split="dev")
    (b / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    b_report(b / "rows.jsonl", b / "report", allow_incomplete=True)
    # E: oal-mission's directory (timing.jsonl with each arm's thread CPU and the solo peak of
    # the first, batches.jsonl as oal-mission writes it), analysed by e_mission.
    e = runs / "e" / "dev"
    _write(e, _parents(DEV, {}), _run("dev", DEV))
    batch = {"arms_run": 96, "peak_rss_mib": 5000.0, "per_arm_peak_mib": 2400.0}
    batch |= {"workers_requested": 2, "workers_admitted": 2, "evidence": "measured"}
    (e / "batches.jsonl").write_text(json.dumps(batch) + "\n")
    em.analyse(e, resamples=200)

    root = tmp_path / "root"
    (root / "experiments/program").mkdir(parents=True)
    for x in "abe":
        (root / f"experiments/program/run_{x}.sh").write_text("")
    plan = pl.make_plan(runs, "eval", 20, mem_gib=64, root=root)["experiments"]
    assert plan["a"]["measured"]["cpu_s_per_unit"] == pytest.approx(3.6 * 8 / a_rows)
    assert plan["b"]["measured"]["cpu_s_per_unit"] == pytest.approx(0.004)
    assert plan["e"]["measured"]["cpu_s_per_unit"] == pytest.approx(30.0)  # E1 thread CPU
    assert (
        plan["e"]["measured"]["cold_cpu_s"] == pytest.approx(2.0)
        and plan["e"]["measured"]["cold_measured"]
    )
    assert plan["e"]["memory"]["peak_rss_gib_per_arm"] == pytest.approx(2400 / 1024, abs=0.01)
    for x in "abe":  # ruling G: the registered plan is the full allocation, uncapped
        assert plan[x]["tier"] == pl.SPECS[x].tiers[0].name, plan[x]
        assert plan[x]["reason"].startswith("registered full"), plan[x]
        assert plan[x]["projected_minutes"] > 0, plan[x]

    cost = rp.EStudy("").cost(e)
    assert cost["peak_rss_mib"] == 2400.0 and cost["threads"] == 2
    html, sections = rp.build_report(runs)
    assert {s.letter: s.status.state for s in sections if s.letter in "abe"} == {
        "a": "development",
        "b": "development",
        "e": "development",
    }
    text = _text(html)
    e_row = "Experiment E (development run) 30.0 s CPU per E1 arm development 2 threads"
    assert f"{e_row}; peak RSS 2,400 MiB" in text
    assert "Experiment B (development run) 4.00 ms CPU per episode development 4 threads" in text
    assert (
        "Experiment A (development run) 11.11 ms worker time per scored row development 8 threads"
        in text
    )


def test_an_e_claim_needs_the_periodic_estimate_over_all_64_parents(tmp_path):
    """A periodic estimate over fewer than the 64 evaluation parents (a converged
    subset) is never printed as a verdict, even beside a complete section."""
    runs = tmp_path / "program"
    _, ev = _e_runs(runs)
    path = ev / "analysis.json"
    a = json.loads(path.read_text())
    a["periodic"]["storage_125_vs_100"]["estimate"]["parents"] = 60
    path.write_text(json.dumps(a))
    _, e = _section(runs, "e")
    primary = e.claims[0]
    assert primary.outcome == rp.NOT_AVAILABLE and "60 of 64" in primary.detail


def test_an_unmeasured_e_cold_start_cost_is_none_not_zero(tmp_path):
    """The report's E cost names no cold-start cost it did not measure; the plan then prices
    cold-start arms as E1 arms."""
    from test_program_e_mission import DEV, _parents, _run, _write

    from oal.program import e_mission as em
    from oal.program import plan as pl

    e = tmp_path / "program" / "e" / "dev"
    run = _run("dev", DEV)
    run["arms"] = [x for x in run["arms"] if x.startswith("E1")]
    rows = [r for r in _parents(DEV, {}) if str(r["arm"]).startswith("E1")]
    _write(e, rows, run)
    timing = [json.loads(x) for x in (e / "timing.jsonl").read_text().splitlines()]
    kept = [t for t in timing if str(t["arm"]).startswith("E1")]  # the E1 arms ran, nothing else
    (e / "timing.jsonl").write_text("".join(json.dumps(t) + "\n" for t in kept))
    em.analyse(e, resamples=200)
    cost = rp.EStudy("").cost(e)
    assert cost["seconds_per_unit"] > 0 and cost["seconds_per_cold_arm"] is None
    measured = pl.measured_cost(tmp_path / "program", "e")
    assert measured["cold_cpu_s"] == measured["cpu_s_per_unit"]
    assert measured["cold_measured"] is False


def test_scored_rows_and_engine_runs_are_distinct_counts():
    """Ruling I: a cut condition's executed twin and the baseline are engine runs, not rows;
    the cost record and the report keep the two counts apart."""
    from oal.program import a_rules

    manifest = {"throughput_measured": {"wall_s": 6.0}, "engine_runs": 3, "workers": 1}
    c = a_rules.cost_from_manifest(manifest, rows=1)
    assert c["rows"] == 1 and c["engine_runs"] == 3
    assert c["worker_seconds_per_engine_run"] == pytest.approx(2.0)
    assert c["worker_seconds_per_scored_row"] == pytest.approx(6.0)


def test_the_report_shows_scored_rows_and_engine_runs_apart(tmp_path):
    """Ruling I: the engineering section prints A's scored rows and engine runs as two counts,
    also for the invocation history a resumable sweep records."""
    runs = tmp_path / "program"
    d = runs / "a" / "dev" / "analysis"
    d.mkdir(parents=True)
    cost = {"invocations": 1, "worker_seconds": 3.5, "engine_runs": 1764, "rows": 1008}
    (d / "summary.json").write_text(json.dumps({"cost": cost}))
    text = _text(rp.build_report(runs)[0])
    assert "3.5 worker-seconds for 1,008 scored rows" in text
    assert "1,764 engine runs (executed twins and baselines included; not a row count)" in text


def test_a_gate_record_of_another_freeze_or_native_module_opens_nothing(tmp_path, a_eval_namespace):
    """The gates must have run on the frozen build: a record bound to another freeze
    fingerprint or another native module, or one that never completed, is no gate record."""
    runs = tmp_path / "program"
    d = _bind(runs, "a")
    _a_analyse(d, a_eval_namespace)
    good = json.loads((runs / "gates.json").read_text())
    assert _section(runs, "a")[1].status.state == "complete"
    for key, value in (
        ("freeze_fingerprint", "0" * 64),
        ("native_module_sha256", "0" * 64),
        ("complete", None),
    ):
        (runs / "gates.json").write_text(json.dumps({**good, key: value}))
        _, a = _section(runs, "a")
        assert a.status.state == "not_run" and "frozen build" in a.status.reason, key
        assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}
