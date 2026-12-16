"""One exit convention for every runner and module of the program, which the launcher
(oal.program.launch) relies on: 0 done; 2 refused before doing anything; 3 a registered check
failed or a gate blocks (a genuine result, never retried); anything else an infrastructure
failure, retried at most twice. A refusal never leaves as ``SystemExit(str)`` (exit 1, which the
launcher would retry as a crash)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from oal.program import d_rl, e_mission, freeze, launch, plan, seeds

REPO = Path(__file__).resolve().parents[2]


def test_the_launcher_retries_only_what_is_neither_done_refused_nor_blocked():
    c = launch.classify
    assert c(0, windowed=False, window_over=False) == "done"
    assert c(2, windowed=False, window_over=False) == "refused"
    assert c(3, windowed=False, window_over=False) == "blocked"
    for code in (1, 4, 101, 137, -9, -11):
        assert c(code, windowed=False, window_over=False) == "infrastructure failure"


def test_a_freeze_refusal_exits_2(tmp_path, monkeypatch):
    """A held-out freeze that differs from the recorded one is refused before anything."""
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "freeze.json").write_text(json.dumps({"fingerprint": "another", "mode": "eval"}))
    rec = {"mode": "eval", "fingerprint": "this", "frozen": True, "created_utc": "t"}
    monkeypatch.setattr(freeze, "build_record", lambda *a, **k: rec)
    assert freeze.main(["--mode", "eval", "--runs", str(runs)]) == 2


def test_a_plan_written_after_held_out_rows_is_refused_with_exit_2(tmp_path):
    runs = tmp_path / "runs"
    args = ["make", "--mode", "eval", "--runs", str(runs), "--workers", "4"]
    (runs / "a/eval").mkdir(parents=True)
    assert plan.main(args) == 2  # no evaluation freeze record yet
    (runs / "freeze.json").write_text(json.dumps({"fingerprint": "fp", "git_revision": "r"}))
    (runs / "a/eval/rows.jsonl").write_text('{"seed": 100000}\n')
    assert plan.main(args) == 2  # held-out rows before the plan
    assert not (runs / "plan.json").exists()


def test_refused_analyses_exit_2_and_never_as_systemexit_text(tmp_path, capsys):
    assert e_mission.main([str(tmp_path)]) == 2
    assert "no rows.jsonl" in capsys.readouterr().err
    (tmp_path / "rows.jsonl").write_text('{"seed": 1}\n{"seed": \n')
    assert e_mission.main([str(tmp_path)]) == 2
    with pytest.raises(e_mission.MissionInputError):
        e_mission.read_jsonl(tmp_path / "rows.jsonl")
    d = tmp_path / "d"
    d.mkdir()
    assert d_rl.main([str(d)]) == 2  # no plan.json: not a pilot directory
    assert "not a pilot directory" in capsys.readouterr().err


def test_an_overlapping_seed_registry_is_a_failed_check(tmp_path):
    reg = tmp_path / "seeds.toml"
    mapping = "\n".join(
        f'{g} = "identity"' for g in ("split_generator", "incident_generator", "mission_generator")
    )
    reg.write_text(
        f"schema = 1\n[mapping]\n{mapping}\n"
        '[[namespace]]\nname = "a"\nheld_out = false\nstart = 1\nstop = 10\n'
        '[[namespace]]\nname = "b"\nheld_out = false\nstart = 5\nstop = 6\n'
    )
    with pytest.raises(ValueError):
        seeds.check(seeds.load(reg))
    assert seeds.main(["--check", "--registry", str(reg)]) == 3


def test_a_malformed_frozen_rule_is_refused_with_exit_2(tmp_path):
    frozen = tmp_path / "rstar.json"
    frozen.write_text(json.dumps({"schema": "other"}))
    script = (
        f'source "{REPO}/experiments/program/common.sh"; PROGRAM_PY="{sys.executable}"; '
        f'PROGRAM_FROZEN="{frozen}"; program_rstar'
    )
    r = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False, env=dict(os.environ)
    )
    assert r.returncode == 2, r.stderr
    assert "expected schema" in r.stderr and "Traceback" not in r.stderr
