"""The report reads what the launcher records: C's admission on F's corpus, launches that ran
nothing and why, a study whose retries are spent, lines of an earlier freeze and the earlier
evaluation freezes a freeze record lists (experiments/program/run_all.sh, oal.program.launch,
oal.program.freeze)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from test_program_report import FP, _bind, _section

from oal.program import report as rp

INLINE = r"</?(?:strong|em|code|span|a|abbr|sup|sub|b|i|small)\b[^>]*>"
OTHER = "e" * 64  # an earlier freeze's fingerprint


def _text(html: str) -> str:
    """The page's words as a reader sees them: inline tags join, other tags separate."""
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", " ", html, flags=re.DOTALL)
    t = re.sub(INLINE, "", t)
    return rp.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))


def stray_spaces(html: str) -> list[str]:
    """Every stray space a reader would see outside the verbatim deviation log: two spaces
    between words, a space before a comma, stop, semicolon, colon or closing bracket, or after
    an opening one."""
    t = re.sub(r"<section id=deviations.*?</section>", " ", html, flags=re.DOTALL)
    t = re.sub(r"<svg.*?</svg>|<style>.*?</style>", "\n", t, flags=re.DOTALL)
    t = re.sub(r"<[^>]+>", "\n", re.sub(INLINE, "", t))
    out = []
    for line in rp.unescape(t).splitlines():
        out += re.findall(r".{0,30}(?:\S {2,}\S| [,.;:)\]](?=\s|$)|[(\[] ).{0,20}", line.strip())
    return out


def _end(name: str, **kw) -> dict:
    row = {"name": name, "exit": 0, "wall_s": 60.0, "threads": 5, "status": "done"}
    return row | {"attempts": [{"exit": 0}], "restarts": 0, "failures": []} | kw


def _write_steps(runs: Path, rows: list[dict]) -> None:
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _admission(runs: Path, *, admitted: bool, fingerprint: str = FP) -> dict:
    """F's record f/eval/c_admission.json and run_all.sh's c-admission line for it."""
    doc = {
        "schema": "oal.f.c_admission/1",
        "c_admitted": admitted,
        "problems": [] if admitted else ["leakage.L3", "export train"],
        "rental": {"decision": "no-go", "dryrun": "fail", "dryrun_why": "exact match"},
        "audit_passed": True,
    }
    path = runs / "f" / "eval" / "c_admission.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(raw)
    return {
        "name": rp.ADMISSION_STEP,
        "exit": 0 if admitted else 3,
        "wall_s": 0.0,
        "threads": 0,
        "status": "admitted" if admitted else "not admitted",
        "reason": "C's dependency on F read from F's production corpus",
        "freeze_fingerprint": fingerprint,
        "utc": "2026-12-20T10:00:00Z",
        "admission_record": str(path),
        "admission": doc,
        "admission_record_sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_c_admission_is_shown_from_the_record_with_its_hash(tmp_path):
    """C's admission line (run_all.sh dep_ok) gets its own table under the entry gates: the
    decision, F's audit, the failing properties by name, the rental's state and the record's
    hash, checked against the record on disk; the launch table does not repeat it."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    line = _admission(runs, admitted=True)
    _write_steps(
        runs,
        [
            _end("gates", freeze_fingerprint=FP),
            _end("f", freeze_fingerprint=FP, status="blocked", exit=3),
            line,
        ],
    )
    html, _ = rp.build_report(runs)
    gates = html[
        html.index("<section id=gates>") : html.index(
            "</section>", html.index("<section id=gates>")
        )
    ]
    text = _text(gates)
    assert "C's admission on F's corpus" in text
    row = re.search(r"<tr><td>2026-12-20T10:00:00Z</td>(.*?)</tr>", gates).group(1)
    cells = [_text(c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row)]
    assert cells[:5] == [
        "admitted",
        "passed",
        "none",
        "no-go; exact-resume dry run fail",
        line["admission_record_sha256"][:16],
    ]
    assert cells[5] == "the record on disk is the one recorded"
    eng = html[html.index("<section id=engineering>") :]
    assert "step c-admission" not in eng[: eng.index("</section>")]
    # An edited record no longer matches the line; a refusal names the failing properties.
    (runs / "f" / "eval" / "c_admission.json").write_text("{}")
    assert "differs from the one recorded" in _text(rp.build_report(runs)[0])
    _write_steps(runs, [_end("gates", freeze_fingerprint=FP), _admission(runs, admitted=False)])
    text = _text(rp.build_report(runs)[0])
    assert "not admitted" in text and "leakage.L3; export train" in text


def test_without_an_admission_line_the_report_says_no_check_is_recorded(tmp_path):
    runs = tmp_path / "program"
    _bind(runs, "a")
    _write_steps(runs, [_end("gates", freeze_fingerprint=FP)])
    text = _text(rp.build_report(runs)[0])
    assert "No admission check is recorded" in text


def test_launches_that_ran_nothing_are_listed_with_their_reasons(tmp_path):
    """A study run_all.sh did not start (an entry gate, C's dependency, a window) is listed
    under Everything not run with the reason its line gives, and its launch row carries it; a
    line of an earlier freeze is not this run's."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    why = "needs ['f'] complete at its full tier"
    rows = [
        _end("gates", freeze_fingerprint=FP),
        _end(
            "c",
            status="not run",
            reason="entry gate (G0) not passed",
            exit=0,
            freeze_fingerprint=OTHER,
        ),
        _end("c", status="not run", reason=why, wall_s=0.0, freeze_fingerprint=FP),
        _end("e", status="skipped", reason="tier omit", wall_s=0.0, freeze_fingerprint=FP),
    ]
    _write_steps(runs, rows)
    html, _ = rp.build_report(runs)
    unrun = _text(html[html.index("<section id=not-run>") :].split("</section>")[0])
    assert f"run_all launch of Experiment C: not run: {why}." in unrun
    assert "run_all launch of Experiment E: skipped: tier omit." in unrun
    assert "entry gate (G0) not passed" not in unrun
    eng = _text(html[html.index("<section id=engineering>") :].split("</section>")[0])
    assert f"not run: {why}" in eng
    assert f"earlier freeze (fingerprint {OTHER[:12]}), not this run" in eng


def test_a_study_whose_retries_are_spent_is_incomplete_and_says_why(tmp_path):
    """The launcher's "not run" line after three attempts under this freeze (launch.refusal)
    makes the study incomplete, with that reason, whether or not it wrote rows."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    refused = _end(
        "a",
        status="not run",
        exit=2,
        wall_s=0.0,
        classification="refused",
        retries_spent=3,
        reason="3 attempts under freeze ffff at tier 1024 are recorded over 3 launches",
        freeze_fingerprint=FP,
    )
    _write_steps(runs, [_end("gates", freeze_fingerprint=FP), refused])
    html, a = _section(runs, "a")
    assert a.status.state == "incomplete" and rp.RETRIES_SPENT in a.status.qualifiers
    assert a.status.reason.startswith("its retries are spent: 3 attempts are recorded")
    assert {c.outcome for c in a.claims} == {rp.NOT_AVAILABLE}
    sec = _text(html.split("<section id='exp-a'")[1].split("</section>")[0])
    assert "its retries are spent: 3 attempts are recorded" in sec
    # The same line of an earlier freeze, or with retries left, says nothing of this run.
    _write_steps(runs, [refused | {"freeze_fingerprint": OTHER}])
    assert rp.RETRIES_SPENT not in _section(runs, "a")[1].status.qualifiers
    _write_steps(runs, [refused | {"retries_spent": 2}])
    assert rp.RETRIES_SPENT not in _section(runs, "a")[1].status.qualifiers


def test_lines_of_an_earlier_freeze_are_labelled_and_not_counted_as_this_run(tmp_path):
    """An interrupted launch and a gate record of another freeze carry its fingerprint; the
    run plan's measured minutes count this freeze's launches only."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    plan = {
        "mode": "eval",
        "workers": 5,
        "created_utc": "2026-12-20T09:00:00Z",
        "experiments": {"a": {"tier": "full", "threads": 5, "projected_minutes": 10.0}},
    }
    (runs / "plan.json").write_text(json.dumps(plan))
    rows = [
        _end("a", wall_s=600.0, freeze_fingerprint=OTHER),
        {
            "name": "e",
            "status": "started",
            "pid": 9,
            "freeze_fingerprint": OTHER,
            "started_utc": "2026-12-19T00:00:00Z",
        },
        _end("a", wall_s=120.0, freeze_fingerprint=FP),
    ]
    _write_steps(runs, rows)
    gates = json.loads((runs / "gates.json").read_text())
    (runs / "gates.json").write_text(json.dumps(gates | {"freeze_fingerprint": OTHER}))
    html, _ = rp.build_report(runs)
    eng = _text(html[html.index("<section id=engineering>") :].split("</section>")[0])
    assert (
        f"held-out step e, started 2026-12-19T00:00:00Z, pid 9 (earlier freeze (fingerprint {OTHER[:12]}), not this run)"
        in eng
    )
    plan_rows = html[html.index("<h3>Run plan</h3>") :]
    assert "<td class=num>2.00</td>" in plan_rows and "12.00" not in plan_rows
    g = _text(html[html.index("<section id=gates>") :].split("</section>")[0])
    assert f"under an earlier freeze (fingerprint {OTHER[:12]}), not this run" in g


def test_earlier_evaluation_freezes_the_record_lists_are_disclosed(tmp_path):
    """A new evaluation freeze of a runs directory that ran under another one lists it
    (freeze.earlier_evaluation_freezes); the report discloses each in the provenance and says
    so in the run-integrity line."""
    runs = tmp_path / "program"
    spent = [
        _end(
            "gates",
            status="failed",
            exit=1,
            freeze_fingerprint=OTHER,
            tier="G0-G6",
            classification="infrastructure failure",
            attempts=[{"exit": 1, "classification": "infrastructure failure"}] * 3,
        ),
        _end(
            "gates",
            status="not run",
            exit=2,
            classification="refused",
            retries_spent=3,
            freeze_fingerprint=OTHER,
            tier="G0-G6",
            reason="retries spent",
        ),
    ]
    _write_steps(runs, spent)
    _bind(runs, "a")
    fz = json.loads((runs / "freeze.json").read_text())
    (e,) = fz["earlier_evaluation_freezes"]
    assert e["fingerprint"] == OTHER and e["gates"] == "retries spent"
    html, _ = rp.build_report(runs)
    prov = _text(html[html.index("<section id=provenance>") :])
    assert (
        f"Earlier evaluation freeze {OTHER[:16]}: entry gates retries spent; no study started"
        in prov
    )
    assert "a new commit after the entry gates' retries were spent without a verdict" in prov
    head = _text(html.split("</header>")[0])
    assert "This freeze follows one earlier evaluation freeze of the same runs directory" in head
    # A record that lists none says so.
    (runs / "freeze.json").write_text(json.dumps(fz | {"earlier_evaluation_freezes": []}))
    prov = _text(rp.build_report(runs)[0].split("<section id=provenance>")[1])
    assert "Earlier evaluation freezes none listed by the freeze record" in prov


def test_no_page_or_record_line_has_stray_spaces(tmp_path):
    """Text joined from parts never leaves a stray space: a plan record without its date,
    budget or threads, and a C analysis without a recorded contrast 1 reading."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    (runs / "plan.json").write_text(json.dumps({"experiments": {"a": {"tier": "full"}}}))
    _write_steps(runs, [_end("gates", freeze_fingerprint=FP)])
    html, _ = rp.build_report(runs)
    assert stray_spaces(html) == []
    assert "Plan written, no budget, threads not recorded." in _text(html)
    a = {"contrasts": {"c1_full_minus_rule_weighted": {"estimate": 1.0, "n": 4}}}
    assert rp.c_c1_reading(a, {}) == "no reading recorded"
    assert stray_spaces(f"<p>{rp.c_contrast_reading(a)}</p>") == []


def _stopped(name: str, sig: str, code: int, cpu: float, lid: str) -> dict:
    """An end line of a launch the operator stopped, as launch writes it."""
    a = {"exit": code, "classification": "interrupted", "operator_signal": sig, "cpu_s": cpu}
    return _end(
        name,
        status="interrupted",
        classification="interrupted",
        exit=code,
        operator_signal=sig,
        cpu_s=cpu,
        attempts=[a | {"cpu_s_sampled_lower_bound": 300.0} if name == "a" else a],
        launch_id=lid,
        freeze_fingerprint=FP,
    )


def _start(name: str, lid: str, utc: str) -> dict:
    return {
        "name": name,
        "status": "started",
        "launch_id": lid,
        "pid": 7,
        "started_utc": utc,
        "freeze_fingerprint": FP,
    }


def test_every_interrupted_launch_is_counted_and_said_to_be_a_stop_or_a_crash(tmp_path):
    """The rehearsal's steps file: A stopped by SIGTERM, F crashed, E stopped by SIGINT, each
    resumed to done. The report counts all three, says which were the operator's stops (with
    the signal) and which crashed, gives a stopped launch's CPU time as a lower bound and never
    says that no interrupted launch is logged, although E's killed oal-mission invocation
    recorded no end."""
    runs = tmp_path / "program"
    _bind(runs, "a")
    crashed = _end(
        "f",
        status="crashed",
        exit=None,
        classification="crashed",
        cpu_s=None,
        reason="the launch ended with no end record",
        attempts=[{"exit": None, "classification": "crashed", "cpu_s": None}],
        launch_id="f1",
        freeze_fingerprint=FP,
    )
    rows = [
        _end("gates", freeze_fingerprint=FP),
        _start("a", "a1", "2026-12-20T01:00:00Z"),
        _stopped("a", "SIGTERM", -15, 29.695, "a1"),
        _start("a", "a2", "2026-12-20T01:10:00Z"),
        _end("a", launch_id="a2", freeze_fingerprint=FP),
        _start("f", "f1", "2026-12-20T02:00:00Z"),
        crashed,
        _start("f", "f2", "2026-12-20T02:10:00Z"),
        _end("f", launch_id="f2", freeze_fingerprint=FP),
        _start("e", "e1", "2026-12-20T03:00:00Z"),
        _stopped("e", "SIGINT", -2, 420.72, "e1"),
        _start("e", "e2", "2026-12-20T03:10:00Z"),
        _end("e", launch_id="e2", freeze_fingerprint=FP),
    ]
    _write_steps(runs, rows)
    inv = runs / "e" / "eval" / "invocations.jsonl"
    inv.parent.mkdir(parents=True, exist_ok=True)
    start = {"event": "start", "invocation": 1, "pid": 9, "arms_to_run": 768, "arms_done": 0}
    inv.write_text(json.dumps(start | {"started_unix_s": 1.8e9}) + "\n")
    gone = rp.interrupted_launches(rows)
    assert [(g["name"], g["interruption"], g.get("signals")) for g in gone] == [
        ("a", "stopped", ["SIGTERM"]),
        ("f", "crashed", None),
        ("e", "stopped", ["SIGINT"]),
    ]
    html, _ = rp.build_report(runs)
    text = _text(html)
    head = _text(html.split("</header>")[0])
    said = (
        "Three held-out launches (A, F and E) were interrupted (stopped by the operator: A by "
        "SIGTERM and E by SIGINT; crashed: F) and resumed"
    )
    assert "Run integrity: " + said in head
    assert "Interrupted launches " + said in text
    assert "No interrupted launch is logged" not in text
    eng = _text(html[html.index("<section id=engineering>") :].split("</section>")[0])
    assert "pid 7: stopped by the operator (SIGTERM); the stop spent no retry" in eng
    assert "stopped by the operator (SIGINT)" in eng and "crashed: the launch ended" in eng
    # A's stopped attempt: the larger of its recorded and sampled CPU, as a lower bound.
    assert "measured before it ended: 60.0 s wall; at least 300.0 s CPU" in eng
    assert "at least 420.7 s CPU" in eng


def test_a_development_study_whose_retries_are_spent_is_incomplete_with_the_reason(tmp_path):
    """Without an evaluation freeze, three crashed development launches of E and the
    launcher's not-run line make E incomplete (not "development only"), with how the attempts
    ended, and the not-run line is listed with its reason."""
    runs = tmp_path / "program"
    runs.mkdir(parents=True)
    rec = {"mode": "dev", "frozen": False, "fingerprint": FP, "created_utc": "2026-12-20"}
    (runs / "freeze-dev.json").write_text(json.dumps(rec))
    crash = {"exit": None, "classification": "crashed", "cpu_s": None}
    why = (
        "3 attempts under freeze ffff at tier 64x12 are recorded over 3 launches (3 crashed); "
        "no further attempt starts, and e stays incomplete under this freeze"
    )
    rows = [
        _end("e", status="crashed", exit=None, attempts=[crash], freeze_fingerprint=FP)
        for _ in range(3)
    ] + [
        _end(
            "e",
            status="not run",
            exit=2,
            wall_s=0.0,
            classification="refused",
            retries_spent=3,
            reason=why,
            attempts=[],
            freeze_fingerprint=FP,
        )
    ]
    (runs / "steps-dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    html, e = _section(runs, "e")
    assert e.status.state == "incomplete" and rp.RETRIES_SPENT in e.status.qualifiers
    assert e.status.reason.startswith("its retries are spent: 3 attempts are recorded (3 crashed)")
    unrun = _text(html[html.index("<section id=not-run>") :].split("</section>")[0])
    assert f"run_all launch of Experiment E: not run: {why}." in unrun
    sec = _text(html.split("<section id='exp-e'")[1].split("</section>")[0])
    assert "its retries are spent" in sec and "Development only" not in sec


def test_cut_lines_kept_beside_the_records_are_reported(tmp_path):
    """The side records of lines a crash cut short (launch.keep_torn, oal-mission's
    keep_torn) are named in the engineering section with their line counts; without one the
    section says none is kept."""
    from oal.program import launch

    runs = tmp_path / "program"
    _bind(runs, "a")
    _write_steps(runs, [_end("gates", freeze_fingerprint=FP)])
    eng = _text(rp.build_report(runs)[0].split("<section id=engineering>")[1])
    assert "Cut lines kept None: no record holds a final line cut short by a crash." in eng
    steps = runs / "steps.jsonl"
    with steps.open("a") as fh:
        fh.write('{"name": "a", "sta')  # a kill while the end line was written
    launch.append_rows(steps, [_end("a", freeze_fingerprint=FP)])
    inv = runs / "e" / "eval" / "invocations.jsonl.torn"
    inv.parent.mkdir(parents=True)
    inv.write_text('{"schema": "oal.program.torn/1"}\n{"schema": "oal.program.torn/1"}\n')
    eng = _text(rp.build_report(runs)[0].split("<section id=engineering>")[1])
    assert (
        "They are kept for audit and read as no record: runs/program/steps.jsonl.torn, 1 line; "
        "runs/program/e/eval/invocations.jsonl.torn, 2 lines." in eng
    )
