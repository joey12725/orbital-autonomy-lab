"""The experiment runners share one argument convention, environment and output layout.

``experiments/program/common.sh`` is sourced by ``run_a.sh``, ``run_b.sh``, ``run_e.sh`` and
``run_f.sh``.
These checks run no engine and build nothing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from oal.program import b_gaps, e_mission, seeds

REPO = Path(__file__).resolve().parents[2]
PROGRAM = REPO / "experiments" / "program"
RUNNERS = {"a": "run_a.sh", "b": "run_b.sh", "e": "run_e.sh", "f": "run_f.sh"}
# The caller's OAL_RUNS would move the default output root these tests check.
_HOST_ENV = {k: v for k, v in os.environ.items() if k != "OAL_RUNS"}


def _init(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    script = (
        f'source "{PROGRAM / "common.sh"}"; program_init x "" "$@"; '
        'echo "$PROGRAM_SPLIT|$PROGRAM_WORKERS|$PROGRAM_PARENTS|$PROGRAM_OUT|${PROGRAM_REST[*]-}"'
    )
    return subprocess.run(
        ["bash", "-c", script, "runner", *args],
        capture_output=True,
        text=True,
        env={**_HOST_ENV, "OAL_PYTHON": sys.executable, **(env or {})},
        check=False,
    )


def test_every_runner_sources_the_common_layer_and_names_no_output_path_of_its_own():
    for letter, name in RUNNERS.items():
        text = (PROGRAM / name).read_text()
        assert 'source "$(dirname "${BASH_SOURCE[0]}")/common.sh"' in text, name
        assert f"program_init {letter} " in text, name
        for stale in ("b-out", "program/out", "OAL_E_OUT", "b_seeds"):
            assert stale not in text, (name, stale)
    assert not (PROGRAM / "b_seeds.toml").exists()
    assert not (PROGRAM / ".gitignore").exists()
    assert not (PROGRAM / "b-out").exists()


def test_the_common_arguments_and_output_root():
    r = _init(["dev", "--workers", "3", "--parents", "2", "--extra"])
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"dev|3|2|{REPO}/runs/program/x/dev|--extra"
    r = _init(["eval"], env={"OAL_RUNS": "/elsewhere"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "eval|8||/elsewhere/program/x/eval|"


def test_the_interpreter_falls_back_to_the_main_checkout_from_a_worktree_without_a_venv(tmp_path):
    """A worktree has no python/.venv of its own; the runners then use the main checkout's."""
    main = tmp_path / "main"
    (main / "python" / ".venv" / "bin").mkdir(parents=True)
    py = main / "python" / ".venv" / "bin" / "python"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main"]
    subprocess.run([*git, "init", "-q", str(main)], check=True)
    subprocess.run([*git, "-C", str(main), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    wt = tmp_path / "wt"
    subprocess.run([*git, "-C", str(main), "worktree", "add", "-q", str(wt)], check=True)
    script = f'source "{PROGRAM / "common.sh"}"; PROGRAM_ROOT="$1"; program_default_python'
    for root, want in ((wt, py), (main, py)):
        r = subprocess.run(
            ["bash", "-c", script, "runner", str(root)], capture_output=True, text=True, check=False
        )
        assert r.returncode == 0, r.stderr
        assert Path(r.stdout.strip()).resolve() == want.resolve()


@pytest.mark.parametrize(
    "args",
    [[], ["test"], ["eval", "--parents", "2"], ["dev", "--workers", "0"]],
)
def test_bad_arguments_are_refused(args):
    assert _init(args).returncode == 2


@pytest.mark.parametrize("name", sorted(RUNNERS.values()))
def test_each_runner_refuses_a_partial_held_out_run(name):
    r = subprocess.run(
        ["bash", str(PROGRAM / name), "eval", "--parents", "2"],
        capture_output=True,
        text=True,
        env={**os.environ, "OAL_PYTHON": sys.executable},
        check=False,
    )
    assert r.returncode == 2
    assert "development runs only" in r.stderr


def test_the_analyses_take_their_parents_from_the_registry():
    reg = seeds.load()
    dev = seeds.expand(reg, "incident_dev")
    ev = seeds.expand(reg, "incident_eval")
    assert list(b_gaps.DEV_SEEDS) == [int(x) for x in dev]
    assert list(b_gaps.EVAL_SEEDS) == [int(x) for x in ev]
    assert e_mission.EVAL_PARENTS == len(seeds.expand(reg, "mission_eval"))
    mapping = reg["mapping"]
    assert {k: mapping[k] for k in ("incident_generator", "mission_generator")} == {
        "incident_generator": "identity",
        "mission_generator": "identity",
    }
