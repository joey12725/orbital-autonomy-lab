"""What a referee's second reading of the program evidence report asked for (oal.program.report):
each experiment's set-up in plain words with figures taken from the code, results in their own
places and only limits under the limits heading, cited log entries that exist, counts and
columns that add up, and figures that fit a phone. Every row and number here is a synthetic test
fixture; none is a result."""

from __future__ import annotations

import html as htmllib
import json
import re
import tomllib

from oal.program import Fragment
from oal.program import report as rp


def _section(notes=(), tables=(), limits="", letter="c") -> rp.Section:
    return rp.Section(
        letter,
        "T",
        "",
        rp.Status("complete", {}, "r"),
        "eval",
        None,
        [],
        list(tables),
        [],
        limits,
        notes=list(notes),
    )


def _limits(page: str) -> str:
    return htmllib.unescape(re.search(r"<div class=limits>(.*?)</div>", page, re.DOTALL).group(1))


# ----------------------------------------------------------------------- results in their places


def test_the_limits_heading_holds_only_limits_and_each_result_has_its_own_place():
    """A sentence about a table sits right below it, a result with its own heading (C's
    decomposition, F's sealed values) sits under that heading after the decision, and the
    limits heading holds the protocol's limits and the study's own limits, nothing else."""
    table = Fragment(
        "table", "<table><tr><td>1</td></tr></table>", "A table.", "simulated", notes=("Below.",)
    )
    sec = _section(
        notes=[
            rp.Note("A result beside the decision.", "simulated"),
            rp.Block("Status of the sealed values", "<p>Sealed, as stated.</p>"),
            rp.Limit("A study's own limit."),
        ],
        tables=[table],
        limits="The protocol's limit.",
    )
    page = htmllib.unescape(rp.render_section(sec, 1))
    lim = _limits(page)
    assert "The protocol's limit." in lim and "A study's own limit." in lim
    for other in ("A result beside", "Sealed, as stated", "Below.", "Status of the sealed"):
        assert other not in lim, other
    assert page.index("A result beside") < page.index("<h3>Status of the sealed values</h3>")
    assert page.index("Sealed, as stated") < page.index("<div class=limits>")
    # The table's own sentence follows that table, with its evidence label.
    assert page.index("</figure>") < page.index("Below.")
    assert "<p class=notes><span class='ev ev-simulated'>simulated</span> Below.</p>" in page


def _decomposition(**kw) -> dict:
    d = {
        "covered_parents": 12,
        "registered_parents": 12,
        "h_points": 4.25,
        "u_points": 1.5,
        "h_minus_u_points": 2.75,
        "identity_abs_error": 1e-15,
        "h_at_least_five": 0.25,
        "h_at_least_five_parents": 3,
        "withheld": False,
        "reasons": [],
    }
    return d | kw


def test_c_decomposition_is_a_three_row_table_under_its_own_heading():
    """H, U and H - U with plain names, the identity and the concentration, and how to read
    it; a withheld reading shows the reason and no number."""
    a = {"decomposition": _decomposition(), "exclusion_rule": {}}
    b = rp.c_decomposition_block(a, "simulated")
    assert b.heading == "Decomposition of contrast 1" and b.evidence == "simulated"
    rows = re.findall(r"<tr><td[^>]*>(.*?)</td><td class=num>(.*?)</td></tr>", b.html)
    assert [(n.split(":")[0], v) for n, v in rows] == [
        ("H", "4.25"),
        ("U", "1.50"),
        ("H − U", "+2.75"),
    ]
    assert "the full ranker minus R*age (contrast 1)" in rows[2][0]
    text = rp.note_text(b)
    assert "computed from realised outcomes (hindsight)" in text
    assert "after the fact" not in text
    assert "reproduces the unrounded contrast 1" in text and "on 3 parents (25.0%)" in text
    assert "How to read it" in text
    gone = rp.c_decomposition_block(
        {"decomposition": _decomposition(withheld=True, reasons=["a fork is invalid"])},
        "simulated",
    )
    assert "<table>" not in gone.html and "Reading withheld" in gone.html
    assert "4.25" not in gone.html


# ------------------------------------------------------------------------------- experiment E


def _mission() -> dict:
    return tomllib.loads((rp.REPO / "scenarios" / "mission-e.toml").read_text())["mission"]


def test_e_shows_the_development_counts_that_closed_its_comparisons(tmp_path):
    """The development record (e/dev/analysis.json, else the locked eligibility record) gives
    Table E4 its development columns; the unavailable reason points to them by table and full
    path; a development record of other rows is not used."""
    from test_program_e_mission import DEV, EVAL, _parents, _run, _write
    from test_program_report import _bind

    from oal.program import e_mission as em

    runs = tmp_path / "program"
    dev, ev = runs / "e" / "dev", runs / "e" / "eval"
    _write(dev, _parents(DEV, {}, bad={(DEV[0], "E1-nominal-1.00")}), _run("dev", DEV))
    _bind(runs, "e")
    _write(ev, _parents(EVAL, {}, split="eval"), _run("eval", EVAL))
    em.lock_mask(dev)
    a = em.analyse(ev, dev=dev, resamples=200)
    crit = json.loads((dev / em.MASK_FILE).read_text())["convergence_criteria"]
    tables = rp.EStudy("").tables(ev)
    e4 = next(f for f in tables if f.caption.startswith("Table E4:"))
    head = re.findall(r"<th scope=col[^>]*>(.*?)</th>", e4.html)
    assert head[:3] == ["arm", "development: converged", "development: failing criterion"]
    want = crit["E1-nominal-1.00"]
    row = next(r for r in e4.html.split("<tr>") if rp.e_arm_label("E1-nominal-1.00") in r)
    assert f"<td>{want['converged']} of {want['parents']}</td>" in row
    assert f"{em.DEV_PARENTS} development parents" in e4.caption
    assert "runs/program/e/dev/analysis.json" in e4.caption
    e1 = next(f for f in tables if f.caption.startswith("Table E1"))
    assert "development columns of Table E4" in e1.caption
    assert "counts the evaluation parents" in e1.caption
    reason = rp.e_periodic_reason(
        rp.e_dev_criteria(ev, a),
        "storage_125_vs_100",
        "locked mask: x: 16 of 16 development arms did not converge (...)",
    )
    assert reason.endswith("(development columns of Table E4; runs/program/e/dev/analysis.json).")
    # A development record of other rows is not the one the mask read: no columns from it.
    for name in ("analysis.json", em.MASK_FILE):
        if (dev / name).exists():
            doc = json.loads((dev / name).read_text())
            doc["rows_sha256"] = "0" * 64
            (dev / name).write_text(json.dumps(doc))
    assert rp.e_dev_criteria(ev, a) == {}
    e4 = next(f for f in rp.EStudy("").tables(ev) if f.caption.startswith("Table E4:"))
    assert "development: converged" not in e4.html


def test_e_island_times_are_labelled_node_time_with_the_cut_length_from_the_scenario(tmp_path):
    """Table E5's latch times are sums over the island nodes: node-minutes and node-hours, with
    the island size and the cut length (period minus sunlit arc) read from the scenario; sheds
    and bus-safe entries are island counts, thermal trips the whole fleet; Table E6's seconds
    are island node-seconds."""
    from test_program_report import _e_runs

    m = _mission()
    nodes, cut_min = m["neighbourhood"], (m["period_s"] - m["sunlit_s"]) // 60
    assert rp.e_mission_shape() == (nodes, cut_min * 60)
    heads = [c[1] for c in rp.E_RESOURCE_COLUMNS]
    for key, head, *_ in rp.E_RESOURCE_COLUMNS:
        if key.endswith("_cut_s"):
            assert head.endswith("(node-min)"), head
        elif key.endswith("_run"):
            assert head.endswith("(node-h)"), head
    assert "payload sheds (island)" in heads and "bus-safe entries (island)" in heads
    assert "thermal trips (whole fleet)" in heads
    _, ev = _e_runs(tmp_path / "program")
    e5 = next(f for f in rp.EStudy("").tables(ev) if f.caption.startswith("Table E5"))
    assert f"summed over the {nodes} island nodes" in e5.caption
    assert f"The cut lasts {cut_min} minutes" in e5.caption
    assert f"{nodes * cut_min:,} node-minutes" in e5.caption
    ex = rp.e_examples_table({"examples": {"changes": {"seed": 1}}})
    assert "(island node-s)" in ex and "(s)<" not in ex


# ------------------------------------------------------------------------------- experiment A


def test_a3_says_total_or_per_episode_and_takes_the_thermal_columns_from_their_family():
    """Every header says total or per episode; the thermal columns are the coupled-resources
    family's (summed or averaged over its ample conditions), not the nine-condition mean;
    bytes are whole numbers with separators; reserve crossings stay in Table A1 alone."""
    agg = {
        "policy": "p",
        "condition": "PRIMARY aggregate (9 ample, w=1/9)",
        "fallbacks": "2",
        "control_bytes_mean": "17485.8819",
        "duplicate_compute_s_mean": "0.0000",
        "reserve_crossings": "1595",
        "thermal_throttles": "30",
        "thermal_throttle_s_mean": "10.0000",
    }
    fam = [
        {
            "policy": "p",
            "condition": f"A3 {c}m ample",
            "thermal_throttles": str(t),
            "thermal_throttle_s_mean": str(s),
        }
        for c, t, s in ((2, 5, 20.0), (10, 10, 30.0), (30, 15, 40.0))
    ] + [
        {
            "policy": "p",
            "condition": "A1 2m ample",
            "thermal_throttles": "0",
            "thermal_throttle_s_mean": "0.0",
        }
    ]
    t = rp.a_resource_table([agg], [agg, *fam])
    head = re.findall(r"<th scope=col[^>]*>(.*?)</th>", t)[1:]
    assert head and all("total" in h or "per episode" in h for h in head), head
    cells = re.findall(r"<td[^>]*>(.*?)</td>", t)
    assert cells == ["p", "2", "17,486", "0.0", "30", "30.0"]
    assert "reserve crossings" not in t
    assert "coupled resources" in head[-1] and "node-s" in head[-1]


# ------------------------------------------------------------------- B's convention, cited


FIXTURE_LOG = [
    ("140", "3", "An unrelated change.", "None.", "D", "docs/x.md"),
    ("141", "3", "B's empty-prefix convention, disclosed before opening.", "None.", "D", "x"),
]


def test_b_convention_cites_its_log_entry_by_number_or_the_page_is_refused(
    monkeypatch, tmp_path, capsys
):
    """The convention's sentence cites B_CONVENTION_ENTRY by number. A page that states it is
    built only when that entry is in the log on the page and is about the convention; otherwise
    the builder exits 2 with the reason and writes nothing."""
    monkeypatch.setattr(rp, "deviation_entries", lambda root=rp.REPO: FIXTURE_LOG)
    monkeypatch.setattr(rp, "collect", lambda runs, text, studies=None: ([], {}))
    monkeypatch.setattr(rp, "render", lambda s, c, r, t: f"<p>{rp.b_convention_text()}</p>")
    out = tmp_path / "report.html"
    args = ["--runs", str(tmp_path), "--out", str(out)]
    for entry, why in (
        (None, "names no deviation-log entry"),
        (142, "cites deviation-log entry 142, which is not in the log"),
        (140, "cites deviation-log entry 140, which is not about it"),
    ):
        monkeypatch.setattr(rp, "B_CONVENTION_ENTRY", entry)
        assert rp.main(args) == 2
        assert why in capsys.readouterr().err
        assert not out.exists()
    monkeypatch.setattr(rp, "B_CONVENTION_ENTRY", 141)
    assert "Convention (deviation-log entry 141, disclosed before opening)" in (
        rp.b_convention_text()
    )
    assert rp.main(args) == 0 and out.exists()
    # A page that does not state the convention needs no entry.
    monkeypatch.setattr(rp, "B_CONVENTION_ENTRY", None)
    rp.check_citations("<p>no convention here</p>", FIXTURE_LOG)


def test_b_primary_result_is_short_with_its_regimes_in_a_table():
    """The result keeps the comparison sentence and immediate retry's fact; the four regimes are
    a table shown with the result; the convention appears only where it decides a comparison."""
    regimes = sorted({(w, r) for w in ("light", "heavy") for r in ("reserved", "shared")})
    g = {
        (p, w, r): None
        for p in ("query_deadline", "trust", "query_first", "retry_immediately")
        for w, r in regimes
    }
    g |= {("retry_immediately", "heavy", "shared"): 30.0}
    text = rp.b_primary_reading(g, regimes)
    assert "Only immediate retry has a demonstrated range, in 1 of 4 regimes (heavy/shared)." in (
        text
    )
    assert rp.B_CONVENTION_LEAD not in text and len(text) < 600
    claim = rp.Claim(
        "Primary",
        "rule",
        "not observed",
        "simulated",
        "complete",
        text,
        table_html=rp.b_regime_table(g, regimes),
    )
    page = "".join(rp._claims_html([claim]))
    assert page.count("<tr>") == 1 + len(regimes)
    assert page.index("Result:") < page.index("<table>") < page.index("</div></div>")
