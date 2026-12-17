"""Figures, page width, print and colour scheme of the program evidence report
(oal.program.report and the figure functions of the experiment modules): every line and point
can be told apart without colour, no text runs out of its figure, every figure follows the
page's light, dark and print colours, the page fits a 390 px phone without sideways scrolling,
and a printout carries the whole deviation log. Every row and number here is a synthetic test
fixture; none is a result."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser

import numpy as np
import pytest
import test_program_report as tpr
from test_program_b_gaps import full_matrix
from test_program_report import _a_analyse, _b_fixture, _bind, _e_runs

from oal.program import Fragment, a_rules, b_gaps, e_mission
from oal.program import report as rp
from oal.report.html import CSS
from oal.report.svg import Chart, label_overflow, line_swatch

a_eval_namespace = tpr.a_eval_namespace  # the shrunk A evaluation namespace fixture

# The width a figure gets on a desktop page: main is at most 920 px wide with 16 px padding,
# and a section has 16 px padding and a 1 px border on each side.
DESKTOP_FIGURE_PX = 920 - 2 * 16 - 2 * 16 - 2


def _texts(svg: str) -> list[str]:
    return [re.sub(r"<[^>]+>", "", t) for t in re.findall(r"<text\b[^>]*>(.*?)</text>", svg)]


def _dashes(svg: str) -> list[str]:
    """The dash pattern of every data polyline ("" for solid)."""
    return [
        (re.search(r'stroke-dasharray="([^"]*)"', p) or [None, ""])[1]
        for p in re.findall(r"<polyline\b[^>]*>", svg)
    ]


# ----------------------------------------------------------------------------- the fit check


def test_the_fit_check_finds_a_clipped_axis_title_and_an_end_label():
    """A2b to A2e had rotated axis titles longer than the plot height ('... by the deadlin');
    a label at a line end or a reference line can run past the right edge the same way."""
    long = Chart(
        x_domain=(0, 1),
        y_domain=(0, 1),
        x_label="x",
        y_label="Share of offered value staged by the deadline",
        width=420,
        height=300,
    )
    long.axes([0, 1], [0, 1])
    bad = label_overflow(long.render("A2", ""))
    assert len(bad) == 1 and "staged by the deadline" in bad[0]

    short = Chart(x_domain=(0, 1), y_domain=(0, 1), x_label="x", y_label="Share of offered value")
    short.axes([0, 1], [0, 1])
    assert label_overflow(short.render("A2", "")) == []

    short.hline(0.5, "+5 points")  # in an 18-unit right margin
    assert any("+5 points" in b for b in label_overflow(short.render("A2", "")))

    nested = (
        '<svg viewBox="0 0 400 100"><svg x="0" y="0" width="200" height="100" '
        'viewBox="0 0 200 100"><text x="190" y="50" font-size="12">1.25</text></svg></svg>'
    )
    assert label_overflow(nested)  # a panel clips its own text
    assert label_overflow(nested.replace('x="190"', 'x="150"')) == []


def test_the_report_refuses_a_figure_whose_text_leaves_its_box(tmp_path, monkeypatch):
    """The check runs on every figure the report draws, before the page is written."""
    bad = Chart(
        x_domain=(0, 1),
        y_domain=(0, 1),
        x_label="x",
        y_label="Share of offered value credited on time, all (not a funnel stage)",
    )
    bad.axes([0, 1], [0, 1])
    frag = Fragment("figure", bad.render("A2e", ""), "Figure A2: on time.", "simulated")
    with pytest.raises(rp.FigureTextOverflow, match="not a funnel stage"):
        rp._check_fragment(frag)
    rp._check_fragment(Fragment("table", "<table></table>", "Table", "simulated"))

    runs = tmp_path / "program"
    _b_fixture(runs, "dev", range(200_000, 200_003))
    rp.build_report(runs)  # the real figures pass
    monkeypatch.setattr(rp.BStudy, "figures", lambda self, run_dir: [frag])
    with pytest.raises(rp.FigureTextOverflow):
        rp.build_report(runs)


# The narrowest chart box: a 390 px phone less the page's and the section's padding.
PHONE_CHART_PX = 348
# The widest drawing a chart box may hold: on a phone it is scaled to the box, and at this width
# its 13 px labels still read at about 10 px.
MAX_DRAWING = 440


def _drawing_widths(html: str) -> list[tuple[str, float]]:
    """Every drawing inside a chart box, as (its title, its own width in viewBox units); legend
    swatches excluded."""
    out = []
    for box in re.findall(r"<div class=chart-box>(.*?)</div><figcaption>", html, re.DOTALL):
        for svg in re.findall(r"<svg\b[^>]*>", box):
            if 'class="swatch"' in svg:
                continue
            vb = re.search(r'viewBox="([^"]+)"', svg)
            w = float(vb.group(1).split()[2]) if vb else float("inf")
            out.append((svg[:80], w))
    return out


def test_every_figure_the_report_draws_fits_its_box(tmp_path, a_eval_namespace):
    """A, B and E with their own analyses: every figure on the page passes the fit check, and
    every drawing fits a phone's chart box whole: it scales to the box (a viewBox, no minimum
    width in the stylesheet) and is narrow enough to stay readable there, so no part of a
    figure is ever hidden past the right edge (B's four panels are four drawings that wrap)."""
    runs = tmp_path / "program"
    _a_analyse(_bind(runs, "a"), a_eval_namespace)
    _b_fixture(runs, "dev", range(200_000, 200_003))
    _e_runs(runs)
    html, sections = rp.build_report(runs)
    figures = [f for s in sections for f in s.figures]
    assert {s.letter for s in sections if s.figures} >= {"a", "b", "e"}
    assert len(figures) >= 12
    assert label_overflow(html) == []
    widths = _drawing_widths(html)
    assert len(widths) >= 20
    assert [x for x in widths if x[1] > MAX_DRAWING] == []
    assert 'class="wide"' not in html.split("<main>", 1)[1]
    css = rp.EXTRA_CSS + CSS
    assert not re.search(r"svg[^{}]*\{[^}]*min-width", css)
    assert "figure svg{max-width:100%;height:auto}" in rp.EXTRA_CSS
    b1 = next(f for s in sections if s.letter == "b" for f in s.figures)
    assert b1.html.count("<svg") - b1.html.count('class="swatch"') == 4
    assert "<ul class=legend>" in b1.html and "Bars: 95% familywise bounds" in b1.caption


def test_d_training_curves_fit_their_panels(tmp_path):
    from test_d_rl_program import make_pilot

    from oal.program import d_rl

    root = tmp_path / "pilot"
    make_pilot(root)
    data = d_rl.load(root)
    panels = d_rl.training_curve_panels(data)
    assert len(panels) == 3 and all(label_overflow(p) == [] for p in panels)
    assert label_overflow(d_rl.training_curves_svg(data, "Figure D1")) == []


# ----------------------------------------------------------------------------- A2 and A3


@pytest.fixture(scope="module")
def a_figures():
    from test_program_a import POLICIES, evaluation_fixture

    fx = evaluation_fixture(n_eval=40)
    out = a_rules.analyse(
        fx["rows"],
        fx["rstar_doc"],
        POLICIES,
        fx["reg"],
        n_resamples=200,
        freeze=fx["freeze"],
        binding=fx["binding"],
        run_manifest=fx["run_manifest"],
    )
    return out["figures"], [p["name"] for p in out["summary"]["policies"]]


def test_each_a2_stage_has_one_short_axis_title_and_its_stage_as_heading(a_figures):
    figs, _ = a_figures
    names = [n for n in figs if n.startswith("fig_a2_")]
    assert len(names) == 5
    for n in names:
        svg = figs[n]
        texts = _texts(svg)
        assert "Share of offered value" in texts, n
        assert not [t for t in texts if t.startswith("Share of offered value ")], n
        metric = n.removeprefix("fig_a2_").removesuffix(".svg")
        key = {"on_time": "on_time_value"}.get(metric, f"value_{metric}")
        assert a_rules.A2_HEADING[key] in texts, n
        assert label_overflow(svg) == [], n
    # pooled by value, unlike the equal-weight shares of Table A1, and the figure says so
    assert "not comparable with the equal-weight shares of Table A1" in figs["fig_a2_finished.svg"]


def test_a3_lines_differ_without_colour_and_name_their_baseline(a_figures):
    figs, names = a_figures
    adaptive = [n for n in names if n not in rp.A_CONTROLS]
    for n, heading in (
        ("fig_a3_vs_static.svg", "Against static placement"),
        ("fig_a3_vs_local.svg", "Against local-only"),
    ):
        svg = figs[n]
        dashes = _dashes(svg)
        assert len(dashes) == len(adaptive) and len(set(dashes)) == len(adaptive), dashes
        assert heading in _texts(svg) and label_overflow(svg) == []
        for p in adaptive:
            assert f"<title>{p} minus " in svg


def test_a3_shows_static_placement_first_beside_local_with_a_legend_of_lines(
    tmp_path, a_eval_namespace
):
    runs = tmp_path / "program"
    ev = _bind(runs, "a")
    _a_analyse(ev, a_eval_namespace)
    figs = rp.AStudy("").figures(ev)
    (a3,) = [f for f in figs if f.caption.startswith("Figure A3: distribution")]
    assert "against static placement (first" in a3.caption
    h = a3.html
    assert "<div class=panels>" in h
    assert h.index("Against static placement") < h.index("Against local-only")
    legend = h.split("</ul>")[0]
    names = [
        p["name"] for p in json.loads((ev / "analysis" / "summary.json").read_text())["policies"]
    ]
    for i, n in enumerate(names):
        if n in rp.A_CONTROLS:
            assert f"<span>{n}</span>" not in legend  # only the lines drawn
        else:
            assert f"{line_swatch(i)}<span>{n}</span>" in legend


# ----------------------------------------------------------------------------- B


def _b_cells(fail):
    rows = full_matrix(range(200_000, 200_010), fail=fail)
    cells, curves = b_gaps.analyse(rows)
    return cells, curves


def _fail(r):
    out = []
    if r["gap_minutes"] >= 60:
        out.append("service_floor")
    if r["policy"] == "trust" and r["seed"] % 3 == 0:
        out.append("job42_deadline")
    return out


def test_b3_draws_only_the_causes_that_occur_and_names_the_others():
    cells, _ = _b_cells(_fail)
    svg = b_gaps.figure_components(cells, "dev", "fixed", "B3a")
    assert len(re.findall(r"<polyline\b", svg)) == 2 * len(b_gaps.POLICIES)
    texts = " ".join(_texts(svg))
    for code in b_gaps.REASONS:
        assert code not in texts  # plain names only
    assert "Under 90% of value on time" in texts and "Job 42 late" in texts
    desc = re.search(r"<desc>(.*?)</desc>", svg).group(1)
    for r in ("recovery_unverified", "hard_violation", "missed_review", "human_action"):
        assert b_gaps.REASON_LABELS[r].lower() in desc.lower()
    assert "Share of parents failing" in texts and "gap (minutes)" in texts
    assert label_overflow(svg) == []


def test_b_figures_are_legible_at_desktop_width():
    """Text at least 12 px where the figure is drawn at full size, as it is on a desktop page."""
    cells, curves = _b_cells(_fail)
    for svg in (
        b_gaps.figure_curves(curves, "fixed", "dev", "B1"),
        b_gaps.figure_curves(curves, "next_return", "dev", "B2"),
        b_gaps.figure_components(cells, "dev", "fixed", "B3a"),
        b_gaps.figure_components(cells, "dev", "next_return", "B3b"),
    ):
        width = float(re.search(r'viewBox="0 0 ([\d.]+) ', svg).group(1))
        assert width <= DESKTOP_FIGURE_PX
        sizes = [float(s) for s in re.findall(r'<text\b[^>]*font-size="([\d.]+)"', svg)]
        assert sizes and min(sizes) >= 12
        assert label_overflow(svg) == []
    assert "main{max-width:920px;margin:0 auto;padding:16px}" in CSS


def test_b_figures_follow_the_page_colour_scheme(tmp_path):
    """B1 to B3 drew fixed light colours and showed as white blocks on a dark page: every colour
    is now a page variable, with the light value only as the fallback of a standalone file."""
    d = _b_fixture(tmp_path / "program", "dev", range(200_000, 200_003))
    files = sorted((d / "report").glob("figure_b*.svg"))
    assert [f.name for f in files] == [
        "figure_b1.svg",
        "figure_b2.svg",
        "figure_b3.svg",
        "figure_b3_return_aligned.svg",
    ]
    for f in files:
        svg = f.read_text()
        assert not re.search(r'(?:fill|stroke)="#', svg), f.name
        colours = re.findall(r"(?:fill|stroke):([^;\"]+)", svg)
        assert colours and all(c == "none" or c.startswith("var(--") for c in colours), f.name


def test_b_figures_are_the_same_bytes_from_the_same_rows(tmp_path):
    rows = full_matrix(range(200_000, 200_003), fail=_fail)
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    b_gaps.report(p, tmp_path / "one", allow_incomplete=True)
    b_gaps.report(p, tmp_path / "two", allow_incomplete=True)
    for f in sorted((tmp_path / "one").glob("figure_b*.svg")):
        assert f.read_bytes() == (tmp_path / "two" / f.name).read_bytes()


# ----------------------------------------------------------------------------- E4


def _trajectory(seed=7):
    bounds = [i * 5700.0 for i in range(25)]
    t_end = bounds[-1] + 6000.0
    out = []
    for i, f in enumerate(e_mission.FACTORS):
        ticks = [
            {
                "t_s": t,
                "island": [[int(9e5 - 1e5 * i - (t % 5700) * 20), int(300_000 + (t % 900) * 10)]],
            }
            for t in np.arange(0.0, t_end + 1, 300.0)
        ]
        out.append(
            {"seed": seed, "arm": f"E1-nominal-{f:.2f}", "boundaries_s": bounds, "ticks": ticks}
        )
    return out


LAYOUT = {"incident_start_s": 136800.0, "cut_start_s": 140400.0, "cut_end_s": 142500.0}


def test_e4_lines_have_no_end_labels_and_differ_without_colour():
    for what in ("soc", "temp"):
        svg = e_mission.trajectory_plot(_trajectory(), 7, "nominal", what, layout=LAYOUT)
        texts = _texts(svg)
        assert not {"0.75", "1.00", "1.25"} & set(texts), texts
        assert len(set(_dashes(svg))) == 3
        assert 'class="band cut"' in svg and label_overflow(svg) == []


def test_e4_has_a_close_up_of_the_last_cycle_and_the_incident():
    svg = e_mission.trajectory_plot(
        _trajectory(), 7, "nominal", "soc", layout=LAYOUT, close_up=True
    )
    assert "close-up" in " ".join(_texts(svg)) and label_overflow(svg) == []
    # the time axis (middle-anchored ticks) starts at the last cycle (36.4 h here), not at 0
    hours = [float(t) for t in re.findall(r'text-anchor="middle">([\d.]+)</text>', svg)]
    assert hours and min(hours) >= 131100 / 3600
    again = e_mission.trajectory_plot(
        _trajectory(), 7, "nominal", "soc", layout=LAYOUT, close_up=True
    )
    assert again == svg  # deterministic


def test_e4_in_the_report_is_the_whole_run_and_a_close_up_with_line_samples(tmp_path):
    runs = tmp_path / "program"
    _, ev = _e_runs(runs)
    rows = [json.loads(x) for x in (ev / "rows.jsonl").read_text().splitlines()]
    seed = rp.e_typical_parent(rows)
    traj = [
        dict(t, arm=t["arm"].replace("nominal", c))
        for c in ("nominal", "tight")
        for t in _trajectory(seed)
    ]
    (ev / "trajectories.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traj))
    e4 = [f for f in rp.EStudy("").figures(ev) if f.caption.startswith("Figure E4")]
    assert len(e4) == 2 and "close-up" in e4[1].caption and "close-up" not in e4[0].caption
    for f in e4:
        legend = f.html.split("</ul>")[0]
        assert all(line_swatch(i) in legend for i in range(3)) and 'class="mark' not in legend
        assert f.html.count('<svg class="chart"') == 4


# ----------------------------------------------------------------------------- width, print


class _Parents(HTMLParser):
    """The open elements around every <table>."""

    def __init__(self):
        super().__init__()
        self.stack: list[tuple[str, str]] = []
        self.tables: list[list[tuple[str, str]]] = []

    def handle_starttag(self, tag, attrs):
        if tag in (
            "br",
            "img",
            "input",
            "meta",
            "link",
            "hr",
            "line",
            "rect",
            "circle",
            "polygon",
            "polyline",
            "path",
        ):
            return
        if tag == "table":
            self.tables.append(list(self.stack))
        self.stack.append((tag, dict(attrs).get("class") or ""))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def test_every_table_scrolls_inside_its_own_wrapper(tmp_path):
    """At 390 px the hash table of the decision records widened the whole page to 869 px."""
    html, _ = rp.build_report(tmp_path)
    p = _Parents()
    p.feed(html)
    assert len(p.tables) >= 3
    for stack in p.tables:
        assert stack and stack[-1] == ("div", "table-wrap"), stack[-3:]
    assert "SHA-256 in the freeze" in html


def test_the_findings_table_stacks_as_cards_on_a_phone(tmp_path):
    html, _ = rp.build_report(tmp_path)
    assert "<h2 id=findings>Findings at a glance</h2><div class=table-wrap><table>" in html
    phone = rp.EXTRA_CSS[rp.EXTRA_CSS.index("@media (max-width:640px)") :]
    phone = phone[: phone.index("@media print")]
    assert "#findings+.table-wrap thead{" in phone
    assert "#findings+.table-wrap td{display:block;width:auto}" in phone
    # Each card's labels follow the columns as the page writes them (the verdict second).
    for n, label in ((2, "Verdict"), (3, "Question"), (4, "Headline"), (5, "Main limit")):
        assert f'#findings+.table-wrap td:nth-child({n})::before{{content:"{label}"}}' in phone
    assert "min-width:0" in phone  # no 7em first column pushing the verdict off screen
    header = re.search(r"<h2 id=findings>.*?</thead>", html, re.DOTALL).group(0)
    assert [h for h in re.findall(r"<th scope=col>(.*?)</th>", header)][1:] == [
        "verdict",
        "question",
        "headline (estimate, interval, n)",
        "main limit",
    ]


def test_a_printout_carries_the_whole_deviation_log_without_a_script(tmp_path):
    html, _ = rp.build_report(tmp_path)
    assert "<script" not in html
    shut = re.search(
        r"<details class=entries><summary>.*?</summary>(.*?)</details>", html, re.DOTALL
    )
    printed = re.search(r"<div class=print-only><h3>.*?</h3>(.*?)</div></section>", html, re.DOTALL)
    assert shut and printed and shut.group(1) == printed.group(1)
    n = len(rp.deviation_entries())
    assert printed.group(1).count("<tr>") == n + 1
    screen, print_css = rp.EXTRA_CSS.split("@media print", 1)
    assert ".print-only{display:none}" in screen
    assert ".print-only{display:block}details.entries{display:none}" in print_css


def test_no_figure_is_cut_across_printed_pages():
    print_css = rp.EXTRA_CSS.split("@media print", 1)[1]
    assert "figure,tr{break-inside:avoid}" in print_css
    assert ".chart-box,.panels,figure svg{break-inside:avoid}" in print_css
    assert "figure .chart-box{overflow:visible}" in print_css


def test_lines_of_every_series_take_the_page_colours():
    for k in range(1, 9):
        assert f".line.s{k}{{stroke:var(--s{k})}}" in rp.EXTRA_CSS
