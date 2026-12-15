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
RUNNERS = {"a": "run_a.sh", "b": "run_b.sh", "d": "run_d.sh", "e": "run_e.sh", "f": "run_f.sh"}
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


def test_every_runner_checks_the_one_program_freeze_before_it_writes():
    """One freeze record (python/oal/program/freeze.py), one checker (program_freeze in
    common.sh), used by every runner: no runner writes a freeze record of its own."""
    common = (PROGRAM / "common.sh").read_text()
    assert "program_freeze()" in common and "--bind" in common
    for name in RUNNERS.values():
        text = (PROGRAM / name).read_text()
        assert "program_freeze" in text, name
        assert "oal.program.a.freeze" not in text, name
    run_all = (PROGRAM / "run_all.sh").read_text()
    assert '"$HERE/freeze.sh" "$MODE"' in run_all


def test_run_all_calls_every_runner_with_the_unified_arguments():
    text = (PROGRAM / "run_all.sh").read_text()
    assert 'cmd=("$HERE/run_$x.sh" "$MODE" --workers "$threads"' in text
    # The launch order is the plan's: F before E (docs/amendments.md, amendment 8).
    from oal.program import plan as pl

    assert 'read -r -a ORDER <<<"$(pget order)"' in text
    assert pl.ORDER == ("a", "b", "f", "e", "c", "d")
    d = (PROGRAM / "run_d.sh").read_text()
    assert "dev) mode=calibrate" in d and "mode=pilot" in d


def test_the_freeze_binding_refuses_another_build_for_eval_and_rebinds_dev(tmp_path):
    from oal.program import freeze as fz

    def rec(mode: str, fp: str) -> dict:
        return {
            "mode": mode,
            "fingerprint": fp,
            "git_revision": "r" * 40,
            "frozen": mode == "eval",
            "work_tree_clean": True,
            "created_utc": fp,
            "machine": {},
            "resumes": [],
        }

    runs, run_dir = tmp_path / "runs", tmp_path / "runs" / "b" / "eval"
    assert fz.bind_run(runs, rec("eval", "f1"), "b", run_dir)[1] == "bound"
    assert fz.bind_run(runs, rec("eval", "f1"), "b", run_dir)[1] == "resumed"
    assert fz.binding(run_dir)["fingerprint"] == "f1"
    with pytest.raises(fz.FreezeError):
        fz.bind_run(runs, rec("eval", "f2"), "b", run_dir)
    dev_dir = runs / "b" / "dev"
    fz.bind_run(runs, rec("dev", "f1"), "b", dev_dir)
    assert fz.bind_run(runs, rec("dev", "f2"), "b", dev_dir)[1] == "rebound"
    assert fz.binding(dev_dir)["fingerprint"] == "f2"


def _build(tmp_path: Path, split: str, given: Path | None) -> subprocess.CompletedProcess:
    """``program_build`` with a stand-in ``cargo`` that writes fixed ``oal``, ``oal-mission``
    and ``oal-judgment`` files into ``CARGO_TARGET_DIR/release`` (nothing is compiled)."""
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    cargo = fake / "cargo"
    cargo.write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        "for b in oal oal-mission oal-judgment; do "
        'printf "built %s" "$b" > "$CARGO_TARGET_DIR/release/$b"; '
        "done\n"
        # cargo reads CARGO_ENCODED_RUSTFLAGS (0x1f-separated) before RUSTFLAGS: one flag per
        # field, never split on whitespace. Written here with the separators as spaces.
        'printf "%s\\n%s\\n%s\\n%s\\n" "$(printf %s "$CARGO_ENCODED_RUSTFLAGS" | tr "\\037" " ")" '
        '"$CFLAGS" "$OAL_BUILD_SCHEME" "${RUSTFLAGS-unset}" > "$CARGO_TARGET_DIR/cargo-env"\n'
    )
    cargo.chmod(0o755)
    # A stand-in maturin: `build ... -o DIR` writes a wheel holding an oal_engine module that
    # names the build it stands for.
    maturin = fake / "maturin"
    maturin.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'BUILT = \"this tree\"\\n')\n"
    )
    maturin.chmod(0o755)
    script = (
        f'source "{PROGRAM / "common.sh"}"; PROGRAM_SPLIT="$1"; PROGRAM_PY="$2"; '
        'program_build; echo "$OAL_BIN"; echo "PYTHONPATH=${PYTHONPATH:-}" >&2'
    )
    env = {
        **_HOST_ENV,
        "HOME": str(tmp_path),  # no ~/.cargo/bin: the stand-in cargo is the one on PATH
        "PATH": f"{fake}:{os.environ['PATH']}",
        "CARGO_TARGET_DIR": str(tmp_path / "target"),
        # Flags a caller left behind are replaced, never combined with the build's own.
        "RUSTFLAGS": "--cfg left_behind",
        "CARGO_ENCODED_RUSTFLAGS": "--cfg\x1fleft_behind",
    }
    env.pop("OAL_BIN", None)
    env.pop("PYTHONPATH", None)
    if given is not None:
        env["OAL_BIN"] = str(given / "oal")
    return subprocess.run(
        ["bash", "-c", script, "runner", split, sys.executable],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_a_held_out_run_accepts_a_prebuilt_binary_only_if_it_is_this_trees_build(tmp_path):
    """The build is identified by its binary's SHA-256: for eval, a prebuilt OAL_BIN (built,
    say, from uncommitted code) must be byte-identical to what this tree builds."""
    built = tmp_path / "target" / "release"
    other = tmp_path / "other"
    other.mkdir()
    for b in ("oal", "oal-mission", "oal-judgment"):
        (other / b).write_text(f"built {b}")
    # Byte-identical prebuilt binaries are accepted (the run uses this tree's identical build).
    r = _build(tmp_path, "eval", other)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(built / "oal")
    # A prebuilt oal (or oal-mission, or oal-judgment) that differs from this tree's build is
    # refused.
    for b in ("oal", "oal-mission", "oal-judgment"):
        (other / b).write_text("built from another tree")
        r = _build(tmp_path, "eval", other)
        assert r.returncode == 2, r.stderr
        assert "is not the build of this tree" in r.stderr and b in r.stderr
        (other / b).write_text(f"built {b}")
    # Development runs take OAL_BIN as given; without it every split builds.
    (other / "oal").write_text("built from another tree")
    r = _build(tmp_path, "dev", other)
    assert r.returncode == 0 and r.stdout.strip() == str(other / "oal"), r.stderr
    r = _build(tmp_path, "eval", None)
    assert r.returncode == 0 and r.stdout.strip() == str(built / "oal"), r.stderr


def test_a_built_run_puts_this_trees_native_module_first(tmp_path):
    """D and F run the native module oal_engine and the freeze record hashes it, so whenever the
    binaries are built (always for eval) the module is built too, from the same tree, as a
    private wheel first on PYTHONPATH: never the interpreter's installed copy. A development
    run given OAL_BIN takes the environment as it is."""
    other = tmp_path / "other"
    other.mkdir()
    for b in ("oal", "oal-mission", "oal-judgment"):
        (other / b).write_text(f"built {b}")
    for split, given in (("eval", None), ("eval", other), ("dev", None)):
        r = _build(tmp_path, split, given)
        assert r.returncode == 0, r.stderr
        path = r.stderr.strip().splitlines()[-1].removeprefix("PYTHONPATH=").split(":")
        first = Path(path[0])
        assert first.parent == tmp_path / "target" / "program-pyext", path
        assert (first / "oal_engine" / "__init__.py").read_text() == 'BUILT = "this tree"\n'
    # The unpacked module is content-addressed: rebuilding the same wheel reuses it.
    assert len(list((tmp_path / "target" / "program-pyext").iterdir())) == 1
    r = _build(tmp_path, "dev", other)
    assert r.returncode == 0 and r.stderr.strip().splitlines()[-1] == "PYTHONPATH=", r.stderr


def test_the_binaries_are_built_the_one_path_independent_way(tmp_path):
    """Program review F2: the build identity (the SHA-256 of oal, oal-mission, oal-judgment and
    the native extension) must not depend on where the repository is checked out. The runners
    build through program_cargo_env, which remaps the checkout, the target directory and the
    cargo home; check.sh builds the same way, the freeze names the scheme, and CONTRIBUTING
    says so. (Two clones at different paths built this way give byte-identical binaries and
    extension; that is too slow for the gate and is checked by hand.)"""
    from oal.program import freeze as fz

    r = _build(tmp_path, "eval", None)
    assert r.returncode == 0, r.stderr
    rust, c, scheme, plain = (tmp_path / "target" / "cargo-env").read_text().splitlines()
    # A RUSTFLAGS left in the environment would be ignored by cargo beside the encoded flags,
    # and would mislead whoever reads it: it is unset.
    assert plain == "unset"
    root = PROGRAM.parent.parent.resolve()
    target = (tmp_path / "target").resolve()
    for flags, opt in ((rust, "--remap-path-prefix="), (c, "-ffile-prefix-map=")):
        assert f"{opt}{root}=/oal" in flags.split(), flags
        assert f"{opt}{target}=/target" in flags.split(), flags
        # rustc and gcc take the last matching prefix: the target directory (often inside the
        # checkout) must come after the checkout.
        assert flags.split().index(f"{opt}{target}=/target") == len(flags.split()) - 1
    assert scheme == fz.BUILD_SCHEME
    common = (PROGRAM / "common.sh").read_text()
    assert f"PROGRAM_BUILD_SCHEME={fz.BUILD_SCHEME}" in common
    assert "export OAL_REPO=$PROGRAM_ROOT" in common
    check = (REPO / "check.sh").read_text()
    first_cargo = check.index("cargo fmt -- --check")
    assert check.index("program_cargo_env") < first_cargo
    assert "source experiments/program/common.sh" in check
    assert "program_cargo_env" in (REPO / "CONTRIBUTING.md").read_text()


def test_a_build_path_with_whitespace_is_refused_clearly(tmp_path):
    """Review finding: the remapping flags held the checkout's path, and cargo split RUSTFLAGS
    (and cc CFLAGS) on whitespace, so a build at a path with a space failed with an obscure
    rustc error. The rustc flags now go as CARGO_ENCODED_RUSTFLAGS, and since CFLAGS has no
    escaping a path with whitespace is refused before cargo runs, naming the path."""
    spaced = tmp_path / "sp ace"
    spaced.mkdir()
    script = f'source "{PROGRAM / "common.sh"}"; program_cargo_env; echo reached'
    for var in ("CARGO_TARGET_DIR", "CARGO_HOME"):
        env = {**_HOST_ENV, "CARGO_TARGET_DIR": str(tmp_path / "target"), var: str(spaced)}
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
        assert r.returncode == 2, (var, r.stdout, r.stderr)
        assert "reached" not in r.stdout
        assert "holds whitespace" in r.stderr and str(spaced) in r.stderr, r.stderr
    # The checkout itself: a copy of common.sh under a path with a space.
    prog = spaced / "experiments" / "program"
    prog.mkdir(parents=True)
    (prog / "common.sh").write_text((PROGRAM / "common.sh").read_text())
    env = {**_HOST_ENV, "CARGO_TARGET_DIR": str(tmp_path / "target")}
    r = subprocess.run(
        ["bash", "-c", f'source "{prog / "common.sh"}"; program_cargo_env; echo reached'],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 2 and "holds whitespace" in r.stderr, r.stderr
    # Without whitespace the flags are encoded one per field, and RUSTFLAGS is unset.
    env = {**_HOST_ENV, "CARGO_TARGET_DIR": str(tmp_path / "target"), "RUSTFLAGS": "-C x"}
    r = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{PROGRAM / "common.sh"}"; program_cargo_env; '
            'printf "%s" "$CARGO_ENCODED_RUSTFLAGS"; echo; echo "${RUSTFLAGS-unset}"',
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert r.returncode == 0, r.stderr
    encoded, plain = r.stdout.splitlines()
    fields = encoded.split("\x1f")
    assert all(f.startswith("--remap-path-prefix=") for f in fields), fields
    assert plain == "unset"


def test_a_budgeted_run_all_runs_a_reduced_e_tier_under_its_timeout(tmp_path):
    """Program review F3: under --budget-minutes every step runs under `timeout`, which can only
    run a program. A reduced E tier of the drop order (here the six E1 arms) used to be launched
    as a shell function, so it exited 127 and never ran. It now goes through run_e.sh --arms.
    The real run_all.sh and common.sh run in a copy of the tree whose runners are stand-ins
    that record how they were called; the plan is made from synthetic development costs."""
    import json
    import shutil
    import time

    from oal.program import plan as pl

    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    prog.mkdir(parents=True)
    for name in ("run_all.sh", "common.sh"):
        shutil.copy(PROGRAM / name, prog / name)
    (root / "python").symlink_to(REPO / "python")
    runs = tmp_path / "runs"
    calls = tmp_path / "calls.log"
    stub = f'#!/bin/sh\necho "$(basename "$0") $*" >> "{calls}"\n'
    for name in [*(f"run_{x}.sh" for x in "abcdef"), "freeze.sh"]:
        (prog / name).write_text(stub)
        (prog / name).chmod(0o755)
    # Synthetic development costs (fixtures): 30 CPU s per E arm, warm or cold, 1 MiB per arm.
    # At 8 E threads the twelve-arm tier projects over E's 45-minute cap, six E1 arms fit.
    e = runs / "program" / "e" / "dev"
    e.mkdir(parents=True)
    per_arm = {
        "E1-nominal-1.00": {"cpu_s_mean": 30.0, "solo_peak_rss_mib_max": 1.0},
        "E2-nominal-1.00": {"cpu_s_mean": 30.0},
    }
    analysis = {"periodic": {}, "unconditional": {}, "cost": {"per_arm": per_arm}}
    e.joinpath("analysis.json").write_text(json.dumps(analysis))
    # The windows count from a first start 11 minutes ago, so E (start offset 10) is due now.
    t0 = int(time.time()) - 11 * 60
    start = {"schema": "oal.program.start/1", "t0_epoch": t0, "mode": "dev", "budget_minutes": 600}
    (runs / "program" / "start-dev.json").write_text(json.dumps(start))
    env = {
        **_HOST_ENV,
        "OAL_PYTHON": sys.executable,
        "OAL_RUNS": str(runs),
        "OAL_BIN": str(tmp_path / "prebuilt" / "oal"),
    }
    r = subprocess.run(
        ["bash", str(prog / "run_all.sh"), "dev", "--workers", "20", "--budget-minutes", "600"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    plan = json.loads((runs / "program" / "plan-dev.json").read_text())
    assert plan["experiments"]["e"]["tier"] == "64x6-E1", plan["experiments"]["e"]
    steps = [
        json.loads(line) for line in (runs / "program" / "steps-dev.jsonl").read_text().splitlines()
    ]
    e_steps = [s for s in steps if s["name"] == "e"]
    assert e_steps and e_steps[-1]["exit"] == 0 and e_steps[-1]["status"] == "done", (
        e_steps,
        r.stderr[-2000:],
    )
    assert "cap 45" in r.stderr  # launched under its window's timeout
    e_calls = [ln for ln in calls.read_text().splitlines() if ln.startswith("run_e.sh")]
    assert e_calls == [f"run_e.sh dev --workers 8 --arms {pl.E_ARMS_E1}"], e_calls
