"""The referee's third reading of the report: F's status line, B's gap, the set-ups of D and
F, what each development run decided, the thread table, B's convention entry, file pointers,
D's peak memory, F1's counts and the charts' natural width."""

from __future__ import annotations

import html as htmllib
import re
import tomllib

from oal.program import report as rp


def _section(letter: str, split: str = "eval", opening=()) -> rp.Section:
    return rp.Section(
        letter,
        "T",
        "",
        rp.Status("complete", {}, "r"),
        split,
        rp.Status("development", {}, "development run") if split == "eval" else None,
        [],
        [],
        [],
        "",
        opening=list(opening),
    )


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text))


def _toml(rel: str) -> dict:
    return tomllib.loads((rp.REPO / rel).read_text())


# ------------------------------------------------------------------------------------ must


def test_f_status_line_names_its_own_demonstration_parents():
    """F's corpus comes from its own demonstration stream, mostly C's training data: its status
    line never says held-out evaluation parents; the other experiments' lines still do."""
    f = htmllib.unescape(rp._status_line(_section("f")))
    assert "held-out evaluation parents" not in f
    assert "on F's own demonstration parents, split into training, development, test and " in f
    assert "none is an evaluation parent of another experiment" in f
    for letter in "abcde":
        assert "on the held-out evaluation parents" in rp._status_line(_section(letter))


def test_b_gap_removes_contact_with_ground_only_as_the_generator_does():
    """The forced gap removes island-ground windows; the island's own links are never cut
    (crates/oal-scenario/src/incident_gen.rs). The set-up says both."""
    gen = (rp.REPO / "crates/oal-scenario/src/incident_gen.rs").read_text()
    assert "are never suppressed. The **forced gap** removes every island-ground window" in (
        " ".join(line.removeprefix("//!").strip() for line in gen.splitlines())
    )
    b = rp.setup_b()
    assert "removes every contact between the island and ground" in b
    assert "The nodes can still talk to each other." in b
    assert "removes all contact" not in b
    t = _toml("scenarios/families/prereg-b-light.toml")["timeline"]
    hours = (t["return_min"] + t["follow_up_min"]) // 60
    assert f"Each parent is an episode of {hours} hours." in b
    assert f"Job 42 starts on node E at minute {t['incident_min']}." in b


# ---------------------------------------------------------------------------------- should


def test_d_and_f_set_ups_take_their_figures_from_the_code():
    """D: A's nine ample conditions, one per parent by a draw on its seed, the island nodes,
    the decision, the reward, the stopping rule and the evaluation parents. F: what a row and
    its label are, the source, the splits and what the corpus is for. Every figure is the
    code's or the configuration's."""
    from oal.program import f_corpus as fc
    from oal.program import seeds
    from oal.rl import mixture as mx
    from oal.rl import pilot as pl

    reg = seeds.load()
    ns = next(e for e in reg["namespace"] if e["name"] == pl.EVAL_NAMESPACE)
    stream = next(e for e in reg["stream"] if e["name"] == "rl_interactions")
    d = rp.setup_d()
    want = {
        str(len(mx.PRIMARY_CONDITIONS)),
        str(len({f for f, _ in mx.PRIMARY_CONDITIONS})),
        str(len(mx.ISLAND)),
        str(len(pl.METHODS)),
        str(len(stream["trainer_seeds"])),
        f"{pl.BUDGET:,}",
        str(ns["stop"] - ns["start"]),
        *(str(m) for m in mx.CUT_MINUTES),
    }
    assert _numbers(d) == want, _numbers(d) ^ want
    for words in (
        "ample-return conditions",
        "seed alone",
        "every other node follows R*",
        "split share at the end of the episode",
        "first complete wave",
    ):
        assert words in d, words
    cfg = fc.load_config()
    full = cfg["tiers"]["full"]
    f = rp.setup_f()
    prod = cfg["profiles"]["production"]
    want = {
        str(len(cfg["salts"])),
        f"{prod['start']:,}",  # the first eligible index (entry 185), not 0
        f"{prod['stop'] - 1:,}",
        str(cfg["max_decisions_per_parent"]),
        *(f"{full[k]:,}" for k in ("train", "dev", "test", "holdout")),
    }
    assert _numbers(f) == want, _numbers(f) ^ want
    assert f"indices {prod['start']:,} to {prod['stop'] - 1:,}" in f
    for words in (
        "decision of an island node",
        "Every valid choice is replayed",
        "demonstration stream",
        "numerical ranker",
        "Qwen contenders",
    ):
        assert words in f, words
    for letter in ("d", "f"):
        page = rp.render_section(_section(letter), 1)
        assert f"<h3>Set-up</h3><p>{htmllib.escape(rp.SETUPS[letter]())}</p>" in page


def test_the_glossary_limits_pairing_to_the_experiments_it_fits():
    parent = dict(rp.GLOSSARY)["parent"]
    assert "In A, B, C and E every policy and condition runs on the same parents" in parent
    assert "D gives each parent one condition" in parent


def test_each_development_line_says_what_that_run_decided():
    """A's development run chose R* and the penalties, C's the age penalty and E's the
    eligibility (all false: no periodic comparison eligible); the others sized the plan."""
    a = htmllib.unescape(rp.render_section(_section("a"), 1))
    assert "It chose R* and the resource-aware rule's penalties" in a
    c = htmllib.unescape(rp.render_section(_section("c"), 1))
    assert "It chose R*age's age penalty" in c
    e = htmllib.unescape(rp.render_section(_section("e", opening=["closed"]), 1))
    assert "It decided that no periodic comparison was eligible" in e
    e = htmllib.unescape(rp.render_section(_section("e"), 1))
    assert "It decided which periodic comparisons were eligible" in e
    b = htmllib.unescape(rp.render_section(_section("b"), 1))
    assert rp.DEV_LINE in b


def test_the_launch_table_gives_the_configured_sum_and_the_footnote_explains_the_peaks():
    """Each launch shows its configured sum (thread_total); the gates have none. The footnote
    says what a sampled peak counts, that the gates have no configured sum, and names the
    determinism tests that show which results do not depend on the number of workers."""
    step = {"name": "c", "exit": 0, "wall_s": 1.0, "threads": 12, "thread_total": 20}
    row = rp._launch_row(step | {"peak_threads_sampled": 36}, "eval", 20, {})
    assert row[4:7] == ["12", "20", "36*"]
    gates = rp._launch_row({"name": "gates", "exit": 0, "threads": 5}, "eval", 20, {})
    assert gates[5] == "none"
    assert rp._launch_row({"name": "d", "exit": 0}, "eval", 20, {})[5] == "not recorded"
    note = rp.thread_note(20, "")
    assert "the configured sum column gives each launch's sum" in note
    assert "The entry gates run the software test suite and have no configured sum." in note
    assert "the interpreters' own and idle pool threads included" in note
    assert "no such test covers C's judgment rows or D's training" in note
    # Every test the footnote names exists where it says.
    tests = {
        "one_and_many_workers_write_identical_files": "crates/oal-cli/src/sweep.rs",
        "one_and_many_workers_write_identical_files_and_a_rerun_resumes": (
            "crates/oal-cli/src/gaps.rs"
        ),
        "rows_do_not_depend_on_the_worker_count_and_a_rerun_resumes": (
            "crates/oal-cli/tests/mission_runner.rs"
        ),
        "test_the_ledger_and_counts_do_not_depend_on_the_workers": "python/tests/test_f_corpus.py",
    }
    flat = note.replace("_ files", "_files")
    for name, where in tests.items():
        assert name in flat, name
        assert re.search(rf"\b(fn|def) {name}\(", (rp.REPO / where).read_text()), name


def test_b_convention_cites_its_entry_in_the_repository_log():
    """The gate: B_CONVENTION_ENTRY names the deviation-log entry that discloses the empty-prefix
    convention, in the decision records this commit holds."""
    assert isinstance(rp.B_CONVENTION_ENTRY, int)
    entries = rp.deviation_entries()
    assert rp.b_convention_problem(entries) is None
    (entry,) = [e for e in entries if e[0] == str(rp.B_CONVENTION_ENTRY)]
    assert "empty-prefix convention, disclosed before opening" in entry[2]
    assert entry[5] == "docs/amendments-before-freeze.md"
    # Not set, missing or about something else: each is a reason.
    for n, why in (
        (None, "names no deviation-log entry"),
        (99_999, "which is not in the log"),
        (1, "which is not about it"),
    ):
        old = rp.B_CONVENTION_ENTRY
        rp.B_CONVENTION_ENTRY = n
        try:
            assert why in rp.b_convention_problem(entries)
        finally:
            rp.B_CONVENTION_ENTRY = old


# ----------------------------------------------------------------------------------- taste


def test_file_pointers_give_the_full_runs_program_path():
    """Captions point to files with their full path from runs/program, as Tables E4 and E6 do."""
    src = (rp.REPO / "python/oal/program/report.py").read_text()
    for short in (" in analysis/", "From analysis/", " in report/table_b1", " in trajectories."):
        assert short not in src, short
    assert "runs/program/a/{run_dir.name}/analysis/table_a1.csv" in src
    assert "runs/program/b/{run_dir.name}/report/table_b1.*" in src
    assert "runs/program/e/{run_dir.name}/trajectories.jsonl" in src


def test_d_time_and_throughput_also_points_to_peak_memory_in_table_d2():
    o = next(x for x in rp.REGISTERED_OUTPUTS if x.output.startswith("Time, throughput and peak"))
    assert ("peak memory", r"^Table D2\b") in o.also
    r = rp.OutputState(o, "shown", "tab-d3", "Table D3", (("peak memory", "tab-d2", "Table D2"),))
    assert rp._output_where(r) == (
        "<a href='#tab-d3'>Table D3</a>; peak memory in <a href='#tab-d2'>Table D2</a>"
    )


def test_f1_counts_carry_separators():
    assert rp._gate_need({"required": 5632}) == "5,632"
    assert rp._gate_need({"min": 1500}) == "at least 1,500"
    assert rp._gate_need({"max": 0.7}) == "at most 0.7"


def test_charts_are_drawn_at_their_natural_width_on_screen():
    """A chart is never drawn wider than its viewBox on screen, so its text keeps its size; the
    rule applies on screen only (print narrows single-panel figures itself)."""
    svg = '<svg class="chart" viewBox="0 0 420 318" role="img"></svg>'
    assert rp.natural_width(svg).startswith('<svg class="chart" style="--nat:420px" viewBox=')
    f = rp._with_desc(rp.Fragment("figure", svg, "Figure A2a: x.", "simulated", "complete"))
    assert 'style="--nat:420px"' in f.html
    assert "@media screen{figure svg.chart[style]{max-width:min(100%,var(--nat))}}" in rp.EXTRA_CSS
