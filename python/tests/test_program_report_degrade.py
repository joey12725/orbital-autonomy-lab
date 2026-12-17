"""The report never fails to build after the one-time run because of how something looks
(oal.program.report): a figure whose text leaves its box is drawn with a note, and a part or a
section that cannot be drawn says so while every other section is drawn as before. The strict
build (the suite and the gate, ``OAL_REPORT_STRICT=1``) still fails on both, and a refusal that
protects correctness or sealed data still refuses. Every row here is a synthetic test fixture."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
from test_program_report import _b_fixture, _first_line, _sections
from test_program_report_referee import _e_full

from oal.program import Fragment, f_seal
from oal.program import report as rp
from oal.report.svg import Chart


@pytest.fixture(scope="module")
def finished(tmp_path_factory) -> Path:
    """A finished development run of B and a complete practice run of E."""
    runs = tmp_path_factory.mktemp("finished") / "program"
    _b_fixture(runs, "dev", range(200_000, 200_003))
    _e_full(runs)
    return runs


def _copy(finished: Path, tmp_path: Path) -> Path:
    runs = tmp_path / "program"
    shutil.copytree(finished, runs)
    return runs


def _section(html: str, anchor: str) -> str:
    m = re.search(rf"<section id='?{anchor}'?[ >].*?</section>", html, flags=re.DOTALL)
    assert m, anchor
    return m.group(0)


def _overflowing() -> Fragment:
    bad = Chart(
        x_domain=(0, 1),
        y_domain=(0, 1),
        x_label="x",
        y_label="Share of offered value credited on time, all (not a funnel stage)",
    )
    bad.axes([0, 1], [0, 1])
    return Fragment("figure", bad.render("B9", ""), "Figure B9: on time.", "simulated")


def test_a_figure_whose_text_leaves_its_box_is_drawn_with_a_note(
    finished, tmp_path, monkeypatch, capsys
):
    runs = _copy(finished, tmp_path)
    frag = _overflowing()
    monkeypatch.setattr(rp.BStudy, "figures", lambda self, run_dir: [frag])
    with pytest.raises(rp.FigureTextOverflow):  # the strict build: the suite and the gate
        rp.build_report(runs)
    monkeypatch.setenv(rp.STRICT_ENV, "0")
    capsys.readouterr()
    html, _ = rp.build_report(runs, tmp_path / "report.html")
    b = _sections(html)["b"]
    assert "Share of offered value credited on time" in b  # the figure is drawn
    assert "Some text of this figure runs outside its drawing and may be cut off" in b
    assert "not a funnel stage" in capsys.readouterr().err
    assert (tmp_path / "report.html").exists()
    # The command line in strict mode refuses the same page.
    with pytest.raises(rp.FigureTextOverflow):
        rp.main(["--runs", str(runs), "--out", str(tmp_path / "strict.html"), "--strict"])


def test_a_section_that_cannot_be_drawn_degrades_alone(finished, tmp_path, monkeypatch, capsys):
    """Legal but unexpected records of a finished run: E's adjusted interval with a missing
    endpoint, a B summary whose row count is missing, a profile record whose band is not a
    number and a placement record of the wrong shape. Each degrades its own part or section to
    "could not be drawn, because", and every other section is drawn exactly as before."""
    monkeypatch.setenv(rp.STRICT_ENV, "0")
    base_html, base = rp.build_report(finished)
    assert {s.letter: s.status.state for s in base}["e"] == "complete"
    runs = _copy(finished, tmp_path)

    # E: one endpoint of the adjusted interaction interval is missing; its tables say so.
    path = runs / "e" / "eval" / "analysis.json"
    a = json.loads(path.read_text())
    a["unconditional"]["interaction"]["nominal"][0] = None
    path.write_text(json.dumps(a))
    html, sections = rp.build_report(runs)
    states = {s.letter: s.status.state for s in sections}
    assert states == {s.letter: s.status.state for s in base}
    e = _sections(html)["e"]
    assert "The tables of experiment E could not be drawn, because TypeError was raised" in e
    assert "<svg" in e  # its figures and verdict are still drawn
    assert (
        next(s for s in sections if s.letter == "e").claims
        == next(s for s in base if s.letter == "e").claims
    )
    for letter in "abcdf":
        assert _sections(html)[letter] == _sections(base_html)[letter], letter

    # B: its summary records no row count; B's whole section says so, E is drawn as before.
    summary = runs / "b" / "dev" / "report" / "summary.json"
    doc = json.loads(summary.read_text())
    doc["rows"] = None
    summary.write_text(json.dumps(doc))
    capsys.readouterr()
    html, sections = rp.build_report(runs)
    b = _sections(html)["b"]
    assert "The section of experiment B could not be drawn, because TypeError" in b
    assert "No verdict: this section could not be drawn" in html
    assert "report: The section of experiment B could not be drawn: TypeError" in (
        capsys.readouterr().err
    )
    assert _sections(html)["a"] == _sections(base_html)["a"]
    assert "The tables of experiment E could not be drawn" in _sections(html)["e"]

    # A profile band that is not a number and a placement record of the wrong shape: those
    # two sections say so; the experiments and the rest of the page are drawn.
    profile = runs / "profile" / "profile.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps(
            {
                "schema": rp.PROFILE_SCHEMA,
                "summary": [{"workload": "a", "cpu_s_per_parent": {"median": "not measured"}}],
            }
        )
    )
    placement = runs / "placement" / "analysis.json"  # a salt block that is not a record
    placement.parent.mkdir(parents=True)
    placement.write_text(json.dumps({"schema": rp.PLACEMENT_SCHEMA, "blocks": [7]}))
    html, _ = rp.build_report(runs)
    assert "Execution profile could not be drawn, because ValueError" in _section(html, "profile")
    assert "Placement screen could not be drawn, because" in _section(html, "placement")
    assert _sections(html)["a"] == _sections(base_html)["a"]
    for title in (
        "Entry gates",
        "Engineering",
        "Deviation log",
        "Registered outputs",
        "Everything",
    ):
        assert f"{title} could not be drawn" not in html, title
    assert "The section of experiment E could not be drawn" not in html

    # The strict build fails on the same records.
    monkeypatch.setenv(rp.STRICT_ENV, "1")
    with pytest.raises(TypeError):
        rp.build_report(runs)


def test_a_section_that_cannot_be_drawn_reads_not_drawn(finished, tmp_path, monkeypatch):
    """A section that could not be drawn has its own state word, "not drawn", in its status
    line, in Registered outputs and in the Not run list, not "incomplete" or "not run"; its
    verdict still says the section could not be drawn."""
    monkeypatch.setenv(rp.STRICT_ENV, "0")
    runs = _copy(finished, tmp_path)
    summary = runs / "b" / "dev" / "report" / "summary.json"
    doc = json.loads(summary.read_text())
    doc["rows"] = None
    summary.write_text(json.dumps(doc))
    html, sections = rp.build_report(runs)
    assert _first_line(_sections(html)["b"]).startswith("Not drawn: The section of experiment B")
    assert "(not drawn)" not in _first_line(_sections(html)["b"])
    b_out = [r for r in rp.resolve_outputs(sections, {}) if r.output.letter == "b"]
    assert b_out and {r.state for r in b_out} == {"not_drawn"}
    outputs = _section(html, "outputs")
    assert (
        "<td>not drawn</td><td class=prose>the study&#x27;s section could not be drawn" in outputs
    )
    not_run = _section(html, "not-run")
    assert "Experiment B: not drawn: The section of experiment B could not be drawn" in not_run
    assert "Experiment B: incomplete" not in not_run and "not drawn · not drawn" not in not_run
    assert "No verdict: this section could not be drawn" in html


def test_refusals_still_refuse_in_a_normal_build(finished, tmp_path, monkeypatch):
    monkeypatch.setenv(rp.STRICT_ENV, "0")
    runs = _copy(finished, tmp_path)

    def sealed(self, run_dir):
        raise f_seal.SealError("the joint model lock is pending")

    with monkeypatch.context() as m:
        m.setattr(rp.EStudy, "tables", sealed)
        with pytest.raises(f_seal.SealError):
            rp.build_report(runs)
        assert rp.main(["--runs", str(runs), "--out", str(tmp_path / "r.html")]) == 2
    unsafe = Fragment("table", "<table><img src=x></table>", "Table B9.", "simulated")
    with monkeypatch.context() as m:
        m.setattr(rp.BStudy, "tables", lambda self, run_dir: [unsafe])
        with pytest.raises(rp.UnsafeFragment):
            rp.build_report(runs)
    rows = runs / "b" / "dev" / "rows.jsonl"
    rows.write_text(rows.read_text() + json.dumps({"backend": "mock"}) + "\n")
    with pytest.raises(rp.MockRowsError):
        rp.build_report(runs)
