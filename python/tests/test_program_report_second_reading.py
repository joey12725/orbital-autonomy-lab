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
    # The parents sentence explains a column; with the column dropped it goes too.
    e1_head = re.findall(r"<th scope=col[^>]*>(.*?)</th>", e1.html)
    assert ("counts the evaluation parents" in e1.caption) == ("parents" in e1_head)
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


# ------------------------------------------------------------------------------- set-ups


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _toml(rel: str) -> dict:
    return tomllib.loads((rp.REPO / rel).read_text())


def test_each_set_up_takes_its_figures_from_the_code():
    """Every figure in a set-up paragraph (minutes, counts, cells, shares) is one the scenario
    files and the experiment modules hold; the paragraphs name the families, the timeline and
    the cells in plain words."""
    from oal.program import a_families as af
    from oal.program import a_rules as ar
    from oal.program import b_gaps as bg
    from oal.program import c_judgment as cj
    from oal.program import e_mission as em

    cuts = [m for m, _ in af.CUTS]
    a_want = {str(x) for x in cuts + [af.batch_size(m) for m in cuts]}
    a_want |= {"125", "50"} & {
        str(int(m) // 10000) for _, v in af.RETURNS for m in re.findall(r"ppm = (\d+)", v)
    }
    a_want |= {str(len(af.FAMILIES)), str(len(ar.CONDITIONS)), str(len(ar.PRIMARY))}
    a = rp.setup_a()
    assert _numbers(a) == a_want, _numbers(a) ^ a_want
    for _, desc, *_ in af.FAMILIES.values():
        name = desc.split(": ")[0].split(" ", 1)[1]
        assert name in a
    assert not re.search(r"\bA[123]\b", a)

    light = _toml("scenarios/families/prereg-b-light.toml")
    heavy = _toml("scenarios/families/prereg-b-heavy.toml")
    t, w = light["timeline"], light["workload"]
    b_want = {str(x) for x in t["gaps_min"]} | {
        str(t["return_min"]),
        str((t["return_min"] + t["follow_up_min"]) // 60),
        str(t["follow_up_min"]),
        str(t["incident_min"]),
        str(t["contact_s"]),
        "42",
        str(w["release_every_min"]),
        str(w["last_release_min"]),
        str(w["jobs_per_release"]),
        str(heavy["workload"]["jobs_per_release"]),
        str(w["fixed_deadline_min"]),
        str(light["capacity"]["competing_ppm"] // 10000),
        str(light["family"]["success_floor_ppm"] // 10000),
        str(len(bg.REASONS)),
        re.search(r"(\d+) min", bg.REASON_LABELS["recovery_unverified"]).group(1),
        str(bg.PASS_SUCCESSES),
        str(bg.PASS_TRIALS),
    }
    b = rp.setup_b()
    assert _numbers(b) == b_want, _numbers(b) ^ b_want

    c = _toml("scenarios/families/prereg-c-judgment.toml")
    c_want = {str(c["timeline"]["cut_s"] // 60), str(len(cj.CELLS))}
    c_want |= {str(x) for x in c["cells"]["ages_s"]} | {str(c["cells"]["busy_services"])}
    c_want |= {str(c["cells"][k] // 10000) for k in ("fresh_accuracy_ppm", "stale_accuracy_ppm")}
    c_want |= {f"{x:g}" for x in cj.WEIGHTS.values()}
    text = rp.setup_c()
    assert _numbers(text) == c_want, _numbers(text) ^ c_want
    assert "node F" in text and "offer" in text

    m = _toml("scenarios/mission-e.toml")["mission"]
    fleet = _toml("experiments/fleet/mixed.toml")
    cool = next(k["cooling_kw"] for k in fleet["types"] if k["name"] == "compute")
    n = m["planes"] * m["per_plane"]
    relays = sum(1 for g in range(n) if g % m["relay_modulus"] in m["relay_residues"])
    e_want = {str(n), str(n - relays), str(relays), str(m["warm_cycles"])}
    e_want |= {str(m["sunlit_s"] // 60), str((m["period_s"] - m["sunlit_s"]) // 60)}
    e_want |= {str(round(f * 100)) for f in em.FACTORS} | {str(m["neighbourhood"])}
    e_want |= {f"{cool:g}", f"{cool * m['tight_compute_cooling_factor']:g}"}
    e_want |= {str(m["return_window_s"] // 60), "1", "2", "3"}  # E1 to E3 are arm names
    e = rp.setup_e()
    assert _numbers(e) == e_want, _numbers(e) ^ e_want
    assert "nominal cooling" in e and "tight cooling" in e and "E1" in e


def test_the_set_up_sits_after_the_question_and_before_the_decision():
    sec = rp.Section(
        "b", "T", "Q?", rp.Status("complete", {}, "r"), "eval", None, [], [], [], "", number=3
    )
    page = rp.render_section(sec, 2)
    i = page.index("<h3>Set-up</h3>")
    assert page.index("<h3>Question</h3>") < i < page.index("Pre-registered decision rule")
    assert htmllib.escape(rp.setup_b()) in page
    for letter in ("d", "f"):  # D and F have their own set-ups (third reading)
        assert "<h3>Set-up</h3>" in rp.render_section(_section(letter=letter), 4)


def test_a_families_carry_plain_names_on_the_page():
    """A's family codes look like table numbers: the forest bands and conditions use the plain
    names (compute surprise, communication uncertainty, coupled resources)."""
    assert rp.a_condition_name("A1 2m ample") == "compute surprise, 2 min, ample"
    assert rp.a_condition_name("A3 30m") == "coupled resources, 30 min"
    assert rp.a_condition_name("Aggregate") == "Aggregate"
    rows = [
        ("Aggregate", [("edf_pull", 3.0, 2.0, 4.0)]),
        ("A1 2m", [("edf_pull", 1.0, 0.5, 1.5)]),
        ("A2 10m", [("edf_pull", 1.0, 0.5, 1.5)]),
    ]
    svg = rp.a_forest_svg(rows, ["edf_pull"], "local_only")
    shown = re.sub(r"<title>.*?</title>", "", svg)
    assert not re.search(r"\bA[123]\b", shown)
    for word in ("compute surprise", "communication uncertainty", "2 min", "10 min"):
        assert word in shown
    # A family heading crosses the reference lines: it carries a halo in the page colour.
    assert '<text class="cat fam"' in svg and ">compute surprise</text>" in svg
    assert "svg.chart text.fam{paint-order:stroke;stroke:var(--surface)" in rp.EXTRA_CSS
    lines = " ".join(rp.CONDITIONS_ADDED["a"])
    assert not re.search(r"\bA[123]\b", lines)
    assert "node F" in " ".join(rp.CONDITIONS_ADDED["c"])
    # A bare "F" is either the node or the experiment: each says which.
    for line in rp.CONDITIONS_ADDED["c"]:
        for m in re.finditer(r"\bF\b", line):
            before = line[max(0, m.start() - 11) : m.start()]
            assert before.endswith(("node ", "Experiment ", "ruling ")), line


# ------------------------------------------------------------------------- D's accounting


def _cells(table: str) -> list[list[str]]:
    body = table.split("<tbody>", 1)[1] if "<tbody>" in table else table
    rows = re.findall(r"<tr>(.*?)</tr>", body, re.DOTALL)
    return [[htmllib.unescape(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r)] for r in rows]


def _int(cell: str) -> int:
    return int(cell.split(" of ")[0].replace(",", ""))


def test_d_choice_columns_add_up_and_the_evaluation_says_what_it_does_not_record():
    """The mismatches split into nothing applied and another entry applied, which add up to
    the mismatches in every training row; the evaluation records only the total."""
    rep = {
        "runs": [
            {
                "policy": "p1",
                "decisions": 1000,
                "train_applied_mismatch": 40,
                "train_applied_none": 25,
                "train_engine_fallbacks": 7,
            },
            {
                "policy": "p2",
                "decisions": 2000,
                "train_applied_mismatch": 12,
                "train_applied_none": 12,
                "train_stale_choices": 3,
            },
        ],
        "evaluation": [
            {"policy": "p1", "checkpoint": "best", "decisions": 500, "applied_mismatch": 9}
        ],
    }
    t = rp.d_choice_table(rep)
    head = re.findall(r"<th scope=col[^>]*>(.*?)</th>", t)
    i_mis = head.index("proposed ≠ applied")
    i_none, i_other = (
        head.index("of which nothing applied"),
        head.index("of which another entry applied"),
    )
    rows = _cells(t)
    train = [r for r in rows if r[1] == "training"]
    assert len(train) == 2
    for r in train:
        assert _int(r[i_none]) + _int(r[i_other]) == _int(r[i_mis])
    ev = next(r for r in rows if r[1].startswith("evaluation"))
    assert _int(ev[i_mis]) == 9 and ev[i_none] == ev[i_other] == "not recorded"
    assert rp.D_NOTHING_APPLIED.startswith("nothing applied: the engine applied no menu entry")


def test_d_timing_shows_training_and_evaluation_beside_elapsed_and_marks_a_resumed_run():
    rep = {
        "runs": [
            {
                "policy": "p1",
                "elapsed_s": 100.0,
                "train_wall_s": 80.0,
                "eval_wall_s": 20.0,
                "decisions_per_s": 50.0,
                "restarts": 0,
            },
            {
                "policy": "p2",
                "elapsed_s": 70.0,
                "train_wall_s": 70.0,
                "eval_wall_s": 0.0,
                "decisions_per_s": 40.0,
                "restarts": 1,
            },
        ]
    }
    t = rp.d_timing_table(rep)
    head = re.findall(r"<th scope=col[^>]*>(.*?)</th>", t)
    assert head[:5] == [
        "run",
        "elapsed (s)",
        "training (s)",
        "evaluation (s)",
        "decisions per training second",
    ]
    rows = _cells(t)
    assert rows[0][0] == "p1" and rows[1][0] == "p2 (resumed)"
    for r in rows:
        assert float(r[1].replace(",", "")) == float(r[2].replace(",", "")) + float(
            r[3].replace(",", "")
        )


# ------------------------------------------------------------------------- not run, two lists


def test_not_run_names_the_sealed_values_apart_and_gives_one_reason_per_item():
    f = _section(
        notes=[
            rp.Outstanding("Contender X (Experiment F)", "pending: no rental authorized"),
            rp.Limit("A limit, not an unrun item."),
        ],
        letter="f",
    )
    f.sealed = "sealed until the joint model lock"
    page = htmllib.unescape(rp._not_run_section([f], {}))
    assert page.count("<h3>Computed and sealed</h3>") == 1
    sealed, unrun = page.split("<h3>Not run</h3>")
    for x in rp.F_SEALED_EXTRA:
        assert f"<li>{x}</li>" in sealed and x not in unrun
    items = re.findall(r"<li>(.*?)</li>", unrun)
    assert "Contender X (Experiment F): pending: no rental authorized." in items
    assert "Freeze manifest: none (runs/program/freeze.json), so no scored run." in items
    assert all(i.endswith(".") and ": " in i for i in items)
    assert "A limit" not in page
    # With nothing sealed there is no sealed list.
    f.sealed = ""
    assert "Computed and sealed" not in rp._not_run_section([f], {})


# ------------------------------------------------------------------------- thread ceiling, G6


def test_the_thread_note_says_only_what_entry_123_and_the_sampled_peaks_support():
    within = rp.thread_note(20, "")
    assert "(entry 123) counts configured threads" in within
    # The plan's sums left pools out, so they show no study within the ceiling (entry 187).
    assert "Every study's configured sum stayed within it." not in within
    assert "so they do not show that a study stayed within it" in within
    assert "sampled separately over the whole process tree" in within
    assert "exceeded" not in within
    over = rp.thread_note(20, "exceeded by D with 21 configured threads")
    assert "The plan's configured sums exceeded it: D with 21 configured threads." in over
    assert "stayed within" not in over and "therefore includes" not in over


def test_g6_says_its_rehearsal_was_software_tests_and_no_real_launch():
    assert "No real launch, termination or watchdog was exercised." in rp.G6_NOT_RENTAL
    assert "Its passing is not the rental conditions of section 7 being met" in rp.G6_NOT_RENTAL
    rows = rp.gate_rows({"gates": {"gates": {"G6": {"status": "passed"}}}}, "")
    g6 = next(r for r in rows if r[0].startswith("G6"))
    assert g6[2].endswith(f"; {rp.G6_REHEARSAL}, no real launch")
    rows = rp.gate_rows({"gates": {"gates": {"G6": {"status": "failed"}}}}, "")
    assert rp.G6_REHEARSAL not in next(r for r in rows if r[0].startswith("G6"))[2]


# ------------------------------------------------------------------------- smaller items


def test_a4_says_when_the_chosen_point_is_at_the_edge_of_its_grid():
    grid = [
        {"canonical": "e1", "energy_multiplier": 1.0, "thermal_multiplier": 1.0},
        {"canonical": "e2", "energy_multiplier": 2.0, "thermal_multiplier": 1.0},
        {"canonical": "e3", "energy_multiplier": 1.5, "thermal_multiplier": 0.5},
    ]
    assert "edge of the grid" in rp.a_grid_edge(grid, "e2")
    assert rp.a_grid_edge(grid, "e3") == ""
    assert rp.a_grid_edge(grid, "missing") == ""


def test_c_heading_asks_what_the_study_can_answer_and_keeps_the_registered_title():
    sec = _section(letter="c")
    sec.title, sec.question, sec.number = "Registered title words", "The question.", 4
    page = htmllib.unescape(rp.render_section(sec, 1))
    h2 = re.search(r"<h2[^>]*>(.*?)</h2>", page).group(1)
    assert rp.TITLE_ANSWERABLE["c"] in h2 and "Registered title words" not in h2
    assert "Registered title:</strong> Registered title words" in page


def test_print_keeps_headings_with_their_content_and_figures_narrow():
    css = rp.EXTRA_CSS.split("@media print", 1)[1]
    assert "h1,h2,h3,summary{break-after:avoid}" in css
    assert ".claim,.limits,figcaption{break-inside:avoid}" in css
    assert "figure .chart-box>svg{display:block;max-width:60%" in css


def test_measured_evidence_names_what_is_measured_here():
    assert rp.EVIDENCE_TEXT["measured"].endswith("pass or fail checks run here.")
    assert rp.DEV_LINE.endswith("It sized the plan and supports no verdict.")


def test_a1_writes_counts_with_separators_and_a_constant_parent_count_once(tmp_path):
    an = tmp_path / "analysis"
    an.mkdir()
    head = "condition,policy,vs_static_pp,mean_split_share,hard_violations,parents\n"
    rows = [
        "PRIMARY,edf_pull,+1.00,0.5,12345,1024\n",
        "PRIMARY,static,+0.00,0.4,7,1024\n",
        "A1 2m ample,edf_pull,,0.5,3,1024\n",
    ]
    (an / "table_a1.csv").write_text(head + "".join(rows))
    t = rp.AStudy("").tables(tmp_path)[0]
    assert "parents" not in re.findall(r"<th scope=col[^>]*>(.*?)</th>", t.html)
    assert "1,024 parents for every policy." in t.caption
    assert "12,345" in t.html and ">12345<" not in t.html
    # Different counts keep the column.
    (an / "table_a1.csv").write_text(head + rows[0] + rows[1].replace(",1024", ",512") + rows[2])
    t = rp.AStudy("").tables(tmp_path)[0]
    assert "parents" in re.findall(r"<th scope=col[^>]*>(.*?)</th>", t.html)
    assert "for every policy" not in t.caption


def test_the_run_integrity_line_points_to_its_details_once(tmp_path):
    """An interrupted launch and sampled peaks above the ceiling: one sentence each, one
    pointer to the engineering section after both."""
    done = {"exit": 0, "wall_s": 1.0, "threads": 5, "status": "done", "attempts": [{"exit": 0}]}
    rows = [
        {"name": "gates", **done, "peak_threads_sampled": 57},
        {"name": "e", "status": "started", "pid": 41, "started_utc": "2026-01-01T00:00:00Z"},
        {"name": "e", "status": "crashed", "pid": 41, "reason": "no end", "wall_s": 9.5},
    ]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    plan = {"mode": "eval", "workers": 5, "thread_ceiling": 20, "experiments": {}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    head = htmllib.unescape(rp.build_report(tmp_path)[0].split("</header>")[0])
    line = re.search(r"<strong>Run integrity:</strong> (.*?)</p>", head).group(1)
    assert line.lower().count("details under engineering measurements") == 1
    assert line.endswith("; details under Engineering measurements.")
    assert "Sampled thread peaks went above 20 in 1 launch step;" in line
    assert "interrupted" in line


def test_a_marked_peak_is_explained_by_the_footnote_alone():
    """A peak above the ceiling carries the mark; the row does not repeat it in its notes. A
    peak above a study's own plan but within the ceiling keeps its note."""
    step = {"name": "c", "exit": 0, "wall_s": 1.0, "threads": 12, "attempts": [{"exit": 0}]}
    over = "sampled peak 36 exceeds the plan's 12 configured threads"
    row = rp._launch_row(
        step | {"peak_threads_sampled": 36, "threads_over_plan": over}, "eval", 20, {}
    )
    assert row[6] == "36*" and "configured threads" not in row[-1]
    over = "sampled peak 15 exceeds the plan's 12 configured threads"
    row = rp._launch_row(
        step | {"peak_threads_sampled": 15, "threads_over_plan": over}, "eval", 20, {}
    )
    assert row[6] == "15" and row[-1] == "peak above the plan's 12 configured threads"


def test_a_status_line_says_its_state_and_qualifiers_once():
    sec = _section()
    sec.status = rp.Status("complete", {}, "complete held-out matrix")
    line = htmllib.unescape(rp._status_line(sec))
    assert "Complete:</span> held-out matrix" in line
    sec.status = rp.Status("incomplete", {}, "full nine-run pilot", ("pilot", "archival prefix"))
    line = htmllib.unescape(rp._status_line(sec))
    assert "full nine-run pilot (archival prefix)" in line and "(pilot" not in line
