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
    d.mkdir(parents=True)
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
        assert _first_line(sec).startswith("Not run."), letter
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
    assert _first_line(b).startswith("Development only.")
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
    assert _first_line(_sections(html)["b"]).startswith("Not run.")
    assert {c.outcome for c in b.claims} == {rp.NOT_AVAILABLE}


def test_held_out_rows_from_another_commit_carry_no_verdict(tmp_path):
    d = _b_fixture(tmp_path, "eval", range(210000, 210002))
    (d / "COMMIT").write_text("commit " + "1" * 40 + "\n")
    (tmp_path / "freeze.json").write_text(json.dumps({"git_revision": "2" * 40}))
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    (tmp_path / "gates.json").write_text(json.dumps({"git_revision": "2" * 40, "gates": gates}))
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
    assert rp.main(["--runs", str(tmp_path), "--out", str(out)]) == 3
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
        assert any("No entries yet" in p for p in log.paragraphs)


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
    """A, B, D, E and F are in one tree: each is read through a shim over its own module;
    C (not merged yet) is not run with the reason."""
    kinds = {x: type(rp.study_for(x)).__name__ for x in rp.LETTERS}
    assert kinds == {
        "a": "AStudy",
        "b": "BStudy",
        "c": "AbsentStudy",
        "d": "DStudy",
        "e": "EStudy",
        "f": "FStudy",
    }
    c = rp.study_for("c").status(Path("/nonexistent/c/eval"))
    assert c.state == "not_run" and "c_judgment" in c.reason


def test_an_e_analysis_from_before_amendment_7_is_stale_not_development(tmp_path):
    d = tmp_path / "e" / "dev"
    d.mkdir(parents=True)
    fp = {"schema": "oal.program.e.row/2", "revision": "abc", "tree_dirty": False, "binary": "b"}
    row = {"seed": 500000, "arm": "E1-nominal-1.00", "split_share": 0.5, "fingerprint": fp}
    (d / "rows.jsonl").write_text(json.dumps({**row, "evidence": FIXTURE}) + "\n")
    run = {"split": "dev", "fingerprint": fp, "seeds": [500000], "arms": ["E1-nominal-1.00"]}
    (d / "run.json").write_text(json.dumps(run))
    (d / "analysis.json").write_text(json.dumps({"all_parents": {}, "confirmatory": {}}))
    st = rp.EStudy("").status(d)
    assert st.state == "incomplete" and "stale" in st.qualifiers


def test_f_development_freeze_shows_gate_values_and_is_development(tmp_path):
    from oal.program import f_audit

    d = tmp_path / "f" / "dev"
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text(json.dumps({"evidence": FIXTURE}) + "\n")
    gates = {"test_decisive": {"min": 150, "pass": False, "value": 58}}
    (d / "freeze.json").write_text(
        json.dumps(
            {
                "schema": f_audit.FREEZE_SCHEMA,
                "status": "development",
                "profile": "development",
                "tier": "smoke",
                "rental": {
                    "decision": "no-go",
                    "corpus_gates": {"checks": gates, "pass": False},
                    "conditions": {"production_status_frozen": False},
                    "unverified": ["token fit"],
                },
            }
        )
    )
    s = rp.FStudy("")
    assert s.status(d).state == "development"
    (t,) = s.tables(d)
    assert "test_decisive" in t.html and "58" in t.html and "no-go" in t.caption
