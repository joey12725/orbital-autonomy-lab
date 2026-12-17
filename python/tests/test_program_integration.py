"""Where the studies meet: the launcher, F's resumable generation, C's exit codes, the plan's
F cost and the modules no study branch owned. One exit convention for every runner and module
(experiments/program/README.md, "The runners"): 0 done; 2 refused before doing anything; 3 a
registered check failed or a gate blocks (never retried); anything else an infrastructure
failure, retried at most twice with identical inputs."""

from __future__ import annotations

import ast
import json
import os
import sys
import time
from pathlib import Path

import pytest

from oal.program import a_families, b_gaps, launch, plan
from oal.qwen import dryrun

REPO = Path(__file__).resolve().parents[2]
PY = REPO / "python"


def _module(name: str, *args: str) -> list[str]:
    return [sys.executable, "-m", name, *args]


def _launch(tmp_path: Path, cmd: list[str], **kw) -> dict:
    """One launch of `cmd` from python/ (so `oal` imports), its row as the launcher wrote it."""
    here = os.getcwd()
    os.chdir(PY)
    try:
        return launch.launch(
            cmd, steps=tmp_path / "steps.jsonl", name=kw.pop("name", "x"), threads=1,
            tier=kw.pop("tier", "full"), **kw,
        )  # fmt: skip
    finally:
        os.chdir(here)


# ----------------------------------------------------------------------------
# No refusal leaves as SystemExit text
# ----------------------------------------------------------------------------


def _program_sources() -> list[Path]:
    """Every module a runner or the launcher reaches."""
    srcs = sorted((PY / "oal" / "program").glob("*.py"))
    return [*srcs, PY / "oal" / "rl" / "pilot.py", PY / "oal" / "qwen" / "dryrun.py"]


def test_no_program_module_exits_with_systemexit_text():
    """`SystemExit("...")` and `sys.exit("...")` print the text and exit 1, which the launcher
    retries as a crash. None is left in the program's modules."""
    bad = []
    for path in _program_sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            f = node.func
            name = (
                f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            )
            if name not in ("SystemExit", "exit"):
                continue
            arg = node.args[0]
            if isinstance(arg, ast.JoinedStr) or (
                isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ):
                bad.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not bad, bad


def test_every_command_line_runs_the_package_module_not_its_main_copy():
    """`python -m oal.program.f_corpus` executes the file as `__main__`, a second copy whose
    `Refused` is not the `oal.program.f_corpus.Refused` that f_audit raises: main()'s
    `except Refused` then missed it and a refusal left as a traceback (exit 1, retried as a
    crash). Every command line therefore calls the package module's main()."""
    bad = []
    for path in _program_sources():
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if not (isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)):
                continue
            body = ast.unparse(node)
            if "main()" in body and "_module.main()" not in body:
                bad.append(str(path.relative_to(REPO)))
    assert not bad, bad


# ----------------------------------------------------------------------------
# The modules no study branch owned
# ----------------------------------------------------------------------------


def test_a_stale_family_manifest_is_refused_with_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(a_families, "stale_files", lambda: ["prereg-a/a1.toml"])
    assert a_families.main(["--check"]) == 2
    assert "stale: prereg-a/a1.toml" in capsys.readouterr().err
    monkeypatch.setattr(a_families, "stale_files", list)
    assert a_families.main(["--check"]) == 0


def test_b_refuses_bad_rows_with_exit_2_and_blocks_on_its_planning_checks_with_3(
    tmp_path, monkeypatch, capsys
):
    out = str(tmp_path / "report")
    assert b_gaps.main([str(tmp_path / "absent.jsonl"), "--out", out]) == 2
    rows = tmp_path / "rows.jsonl"
    rows.write_text("not json\n")
    assert b_gaps.main([str(rows), "--out", out]) == 2
    assert "b_gaps: refused" in capsys.readouterr().err

    def disagree(*_a, **_k):
        raise b_gaps.PlanningCheckFailed("planning checks disagree with the protocol: [...]")

    monkeypatch.setattr(b_gaps, "report", disagree)
    assert b_gaps.main([str(rows), "--out", out]) == 3
    assert "b_gaps: blocked" in capsys.readouterr().err


def test_fs_dry_run_refuses_an_empty_corpus_with_2_and_a_failed_gate_exits_3(
    tmp_path, monkeypatch, capsys
):
    """The exact-resume dry run is F's CPU go/no-go gate: a failed gate is a registered result
    (3, never retried); a corpus directory it cannot read is refused (2) before anything runs."""
    empty = tmp_path / "qwen"
    empty.mkdir()
    assert dryrun.main(["--work", str(tmp_path / "w"), "--data", str(empty)]) == 2
    assert "dryrun: refused" in capsys.readouterr().err
    assert not (tmp_path / "w").exists()
    monkeypatch.setattr(dryrun, "run_gate", lambda *a, **k: {"passed": False})
    assert dryrun.main(["--work", str(tmp_path / "w")]) == 3
    monkeypatch.setattr(dryrun, "run_gate", lambda *a, **k: {"passed": True})
    assert dryrun.main(["--work", str(tmp_path / "w")]) == 0


# ----------------------------------------------------------------------------
# The launcher against C's and F's exit codes
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cmd",
    [
        ("oal.program.c_judgment", "run", "--split", "eval", "--out", "{t}/c", "--bin", "x",
         "--epochs", "3"),
        ("oal.program.c_judgment", "contender", "{t}"),
        ("oal.program.f_corpus", "run", "--profile", "production", "--out", "{t}/f", "--tier",
         "smoke"),
        ("oal.program.f_corpus", "audit", "{t}/nothing"),
        ("oal.program.f_audit", "verify", "{t}/nothing"),
        ("oal.program.f_score", "baselines", "{t}/nothing"),
        ("oal.program.f_seal", "lock", "{t}/nothing", "{t}/contenders.json"),
        ("oal.qwen.dryrun", "--work", "{t}/w", "--data", "{t}"),
    ],
    ids=["c-eval-tier", "c-contender", "f-run", "f-audit", "f-library", "f-score", "f-seal",
         "dryrun"],
)  # fmt: skip
def test_the_launcher_never_retries_a_c_or_f_refusal(tmp_path, cmd):
    """C and F now refuse with exit 2: the launcher records one attempt, classified refused,
    instead of retrying an exit 1 twice as a crash."""
    args = [a.format(t=tmp_path) for a in cmd]
    row = _launch(tmp_path, _module(*args))
    assert row["exit"] == 2, row
    assert row["classification"] == "refused" and len(row["attempts"]) == 1, row


def test_a_retried_f_launch_states_the_tier_of_the_audit_it_reran(tmp_path):
    """F killed inside its audit: the launcher retries it, F resumes its complete generation
    (run.json keeps the generating launch's time) and redoes the audit, whose freeze.json states
    the tier. run_all.sh reads F's tier from freeze.json, so the resumed launch records the tier
    the runner ran rather than falling back to the plan's."""
    f = tmp_path / "f"
    f.mkdir()
    run_json = f / "run.json"
    run_json.write_text(json.dumps({"tier": "smoke", "profile": "development"}))
    old = time.time() - 3600
    os.utime(run_json, (old, old))
    marker = tmp_path / "first-attempt-done"
    script = (
        "import json, os, signal, sys, pathlib\n"
        f"m = pathlib.Path({str(marker)!r})\n"
        "if not m.exists():\n"
        "    m.write_text('killed inside the audit')\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
        f"pathlib.Path({str(f / 'freeze.json')!r}).write_text("
        "json.dumps({'tier': 'smoke', 'profile': 'development'}))\n"
    )
    row = _launch(
        tmp_path, [sys.executable, "-c", script], name="f", tier="full",
        tier_report=f / "freeze.json",
    )  # fmt: skip
    assert row["exit"] == 0 and row["restarts"] == 1
    assert row["failures"] == ["infrastructure failure"]
    assert row["attempts"][0]["exit"] == -9
    assert row["tier"] == "smoke (development)" and row["tier_planned"] == "full"
    assert row["tier_source"] == f"runner ({f / 'freeze.json'})"
    # The generating launch's run.json is not this launch's statement.
    assert launch.reported_tier(run_json, since=time.time() - 60) is None
    run_all = (REPO / "experiments/program/run_all.sh").read_text()
    assert 'f) report=(--tier-report "$RUNS/f/$MODE/freeze.json")' in run_all


# ----------------------------------------------------------------------------
# The plan's F cost against F's audit
# ----------------------------------------------------------------------------


def test_fs_cost_counts_the_generation_and_the_audit_at_their_own_workers(tmp_path):
    """A resumed generation keeps its wall time and workers (run.json) while its audit, which
    now includes the reference-path regeneration, ran in a later launch with its own workers
    (freeze.json cost_measured.audit_jobs). The plan's unit rate charges each at its own."""
    from oal.program import f_audit

    d = tmp_path / "runs" / "f" / "dev"
    d.mkdir(parents=True)
    smoke = {"train": 128, "dev": 32, "test": 32, "holdout": 16}
    freeze = {
        "schema": f_audit.FREEZE_SCHEMA,
        "status": "development",
        "profile": "development",
        "tier": "smoke",
        "tier_quotas": smoke,
        "quotas_met": {"all": True, "cells": {}},
        "cost_measured": {"corpus_wall_s": 40.0, "audit_wall_s": 90.0, "audit_jobs": 2},
    }
    d.joinpath("freeze.json").write_text(json.dumps(freeze))
    d.joinpath("run.json").write_text(
        json.dumps({"tier": "smoke", "tier_quotas": smoke, "jobs": 8})
    )
    d.joinpath("wall.json").write_text(json.dumps({"corpus_s": 1, "audit_s": 95, "dryrun_s": 30}))
    c = plan.measured_cost(tmp_path / "runs", "f")
    assert c["cpu_s_per_unit"] == pytest.approx((40.0 * 8 + 90.0 * 2) / 208)
    # A freeze written before the audit recorded its workers: both at the generation's.
    freeze["cost_measured"].pop("audit_jobs")
    d.joinpath("freeze.json").write_text(json.dumps(freeze))
    c = plan.measured_cost(tmp_path / "runs", "f")
    assert c["cpu_s_per_unit"] == pytest.approx((40.0 + 90.0) * 8 / 208)
    schema = json.loads((REPO / "experiments/program/f_freeze.schema.json").read_text())
    assert "audit_jobs" in schema["properties"]["cost_measured"]["properties"]
