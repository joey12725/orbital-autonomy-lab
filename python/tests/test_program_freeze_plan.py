"""The program freeze (oal.program.freeze), the run plan and the archive (oal.program.plan).
Every cost and row here is a synthetic test fixture."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from oal.program import freeze as fz
from oal.program import plan as pl

REPO = Path(__file__).resolve().parents[2]


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    """A minimal committed tree with every file the freeze hashes."""
    root = tmp_path / "repo"
    for rel in (
        "Cargo.lock",
        "python/uv.lock",
        "experiments/program/seeds.toml",
        "experiments/program/a_policies.toml",
        "experiments/program/frozen/rstar.json",
        "docs/preregistration.md",
        "python/oal/program/x.py",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel + "\n")
    layout = root / "crates/oal-contract/fixtures/layout.json"
    layout.parent.mkdir(parents=True)
    layout.write_text(json.dumps({"schema": "oal.obs/2", "schema_digest": "oal.obs/2:feed"}))
    _git(tmp_path, "init", "-q", str(root))
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "fixture")
    return root


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(
        fz,
        "native_module",
        lambda: {"available": True, "sha256": "0" * 64, "schema_digest": "oal.obs/2:feed"},
    )


def test_freeze_refuses_a_dirty_tree(tmp_path, native):
    root = _repo(tmp_path)
    (root / "docs/preregistration.md").write_text("edited after the freeze\n")
    with pytest.raises(fz.FreezeError, match="clean work tree"):
        fz.build_record("eval", root=root)
    (root / "docs/preregistration.md").write_text("docs/preregistration.md\n")
    (root / "untracked.txt").write_text("x")
    with pytest.raises(fz.FreezeError, match="clean work tree"):
        fz.build_record("eval", root=root)
    rec = fz.build_record("eval", root=root, allow_dirty=True)
    assert rec["frozen"] is False and rec["dirty_paths"]
    assert fz.build_record("dev", root=root)["frozen"] is False


def test_freeze_records_and_binds_the_fingerprint(tmp_path, native):
    root = _repo(tmp_path)
    runs = tmp_path / "runs"
    rec = fz.build_record("eval", root=root)
    assert rec["frozen"] and rec["work_tree_clean"]
    for k in (
        "git_revision",
        "cargo_lock_sha256",
        "uv_lock_sha256",
        "native_module_sha256",
        "schema_digest",
        "seed_registry_sha256",
        "frozen_files",
        "protocol_sha256",
        "analysis_code_digest",
        "machine",
    ):
        assert rec[k], k
    assert "experiments/program/frozen/rstar.json" in rec["frozen_files"]
    assert fz.write_freeze(runs, rec) == (runs / "freeze.json", "written")
    again = fz.build_record("eval", root=root)
    assert fz.write_freeze(runs, again)[1] == "resumed"
    assert len(json.loads((runs / "freeze.json").read_text())["resumes"]) == 1
    (root / "experiments/program/seeds.toml").write_text("changed\n")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "change")
    with pytest.raises(fz.FreezeError, match="never resumed against a different build"):
        fz.write_freeze(runs, fz.build_record("eval", root=root))


def test_freeze_refuses_a_native_schema_that_differs_from_the_layout(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    monkeypatch.setattr(fz, "native_module", lambda: {"available": True, "schema_digest": "x"})
    with pytest.raises(fz.FreezeError, match="differs from the committed layout"):
        fz.build_record("dev", root=root)


def _dev_costs(runs: Path, e1_cpu_s: float, rss_mib: float = 3000.0, workers: int = 3) -> None:
    a = runs / "a/dev/analysis"
    a.mkdir(parents=True)
    a.joinpath("summary.json").write_text(
        json.dumps({"cost": {"worker_seconds_per_scored_row": 0.01}})
    )
    b = runs / "b/dev/report"
    b.mkdir(parents=True)
    b.joinpath("summary.json").write_text(
        json.dumps({"throughput_measured": {"cpu_s_per_episode": 0.002}})
    )
    e = runs / "e/dev"
    e.mkdir(parents=True)
    # The shape oal.program.e_mission.analyse writes (cost.per_arm by arm label).
    per_arm = {"E1-nominal-1.00": {"cpu_s_mean": e1_cpu_s}, "E2-nominal-1.00": {"cpu_s_mean": 1.0}}
    e.joinpath("analysis.json").write_text(
        json.dumps({"periodic": {}, "unconditional": {}, "cost": {"per_arm": per_arm}})
    )
    # The keys oal-mission writes to batches.jsonl (crates/oal-cli/src/bin/oal-mission.rs).
    batch = {"peak_rss_mib": rss_mib * workers, "workers_admitted": workers, "arms_run": 12}
    e.joinpath("batches.jsonl").write_text(
        json.dumps({**batch, "workers_requested": workers, "per_arm_peak_mib": rss_mib}) + "\n"
    )


def _root_with_runners(tmp_path: Path, letters="abe") -> Path:
    root = tmp_path / "root"
    (root / "experiments/program").mkdir(parents=True)
    for x in letters:
        (root / f"experiments/program/run_{x}.sh").write_text("")
    return root


def test_plan_freezes_the_largest_tier_that_fits_each_cap(tmp_path):
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, e1_cpu_s=78.0)
    plan = pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)
    e = plan["experiments"]["e"]
    # 64 x 12 and 64 x 6 E1 arms overrun the 45-minute cap at 8 threads with 20% headroom
    assert e["tier"] == "64x2-nominal" and e["env"]["OAL_E_ARMS"] == pl.E_ARMS_TWO
    assert e["projected_minutes"] <= e["cap_minutes"] == 45
    assert plan["experiments"]["a"]["tier"] == "full" and plan["experiments"]["a"]["protected"]
    for x in "cdf":
        assert plan["experiments"][x]["tier"] == "not run"
        assert "runner absent" in plan["experiments"][x]["reason"]
    assert sum(plan["experiments"][x]["threads"] for x in "abf") <= 20

    cheap = tmp_path / "cheap"
    _dev_costs(cheap, e1_cpu_s=5.0)
    assert (
        pl.make_plan(cheap, "eval", 20, 120, mem_gib=64, root=root)["experiments"]["e"]["tier"]
        == "64x12"
    )
    # a short budget shrinks every cap: min(author cap, budget - 15 - start)
    short = pl.make_plan(cheap, "eval", 20, 40, mem_gib=64, root=root)
    assert short["experiments"]["e"]["cap_minutes"] == 15
    assert short["experiments"]["a"]["cap_minutes"] == 25


def test_plan_bounds_e_workers_by_memory_and_omits_what_cannot_run(tmp_path):
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, e1_cpu_s=5.0, rss_mib=3072.0)
    e = pl.make_plan(runs, "eval", 20, 120, mem_gib=11.5, root=root)["experiments"]["e"]
    assert e["memory"]["workers_that_fit"] == 2 and e["threads"] == 2
    e = pl.make_plan(runs, "eval", 20, 120, mem_gib=6, root=root)["experiments"]["e"]
    assert e["tier"] == "omit" and e["threads"] == 0
    # no measured cost: a budgeted plan cannot size the tier, so it omits (never guesses)
    bare = tmp_path / "bare"
    p = pl.make_plan(bare, "eval", 20, 120, mem_gib=64, root=root)["experiments"]
    assert p["e"]["tier"] == "omit" and p["a"]["tier"] == "full"


def test_the_evaluation_plan_precedes_the_first_scored_row(tmp_path):
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    plan = pl.make_plan(runs, "eval", 8, None, mem_gib=64, root=root)
    assert pl.write_plan(runs, plan) == (runs / "plan.json", "written")
    assert pl.write_plan(runs, pl.make_plan(runs, "eval", 20, 60, root=root))[1] == "kept"
    (runs / "plan.json").unlink()
    d = runs / "a/eval"
    d.mkdir(parents=True)
    d.joinpath("rows.jsonl").write_text('{"seed": 100000}\n')
    with pytest.raises(pl.PlanError, match="precede the first scored row"):
        pl.write_plan(runs, plan)


def test_archive_keeps_complete_consecutive_64_parent_blocks(tmp_path):
    d = tmp_path / "b/eval"
    d.mkdir(parents=True)
    rows = []
    for k in range(140):
        n = 1 if k == 70 else 3  # parent 210070 is partial
        rows += [{"seed": 210000 + k, "i": i} for i in range(n)]
    d.joinpath("rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + '{"seed": 2100'
    )
    rec = pl.archive(d, "b", per_parent=3)
    assert rec["complete_blocks"] == 1
    assert rec["archived_parents"] == [210000, 210063]
    assert rec["archived_rows"] == 64 * 3
    assert rec["residual_rows"] == len(rows) - 64 * 3
    assert 210070 in rec["missing_or_partial_parents"]
    archived = [json.loads(x) for x in d.joinpath("rows.archived.jsonl").read_text().splitlines()]
    assert {r["seed"] for r in archived} == set(range(210000, 210064))
    assert "no formal decision" in json.loads(d.joinpath("archive.json").read_text())["status"]


def test_run_all_dry_run_writes_nothing(tmp_path):
    env = {
        "PATH": "/usr/bin:/bin",
        "OAL_PYTHON": str(Path(__import__("sys").executable)),
        "OAL_RUNS": str(tmp_path),
        "HOME": str(tmp_path),
    }
    r = subprocess.run(
        ["bash", str(REPO / "experiments/program/run_all.sh"), "eval", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "would write" in r.stdout and not any(tmp_path.iterdir())
    bad = subprocess.run(
        ["bash", str(REPO / "experiments/program/run_all.sh"), "eval", "--parents", "2"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad.returncode == 2


def test_a_dirty_resume_unfreezes_the_record_and_the_binding(tmp_path, native):
    """The fingerprint does not cover the dirty state: a resume from a dirty tree
    (OAL_ALLOW_DIRTY=1) keeps the fingerprint, so it must say frozen: false where the report
    reads it."""
    root = _repo(tmp_path)
    runs, run_dir = tmp_path / "runs", tmp_path / "runs/a/eval"
    clean = fz.build_record("eval", root=root)
    assert fz.bind_run(runs, clean, "a", run_dir)[1] == "bound"
    assert fz.binding(run_dir)["frozen"] is True
    (root / "notes.txt").write_text("not hashed by the freeze")
    dirty = fz.build_record("eval", root=root, allow_dirty=True)
    assert dirty["fingerprint"] == clean["fingerprint"] and dirty["frozen"] is False
    assert fz.bind_run(runs, dirty, "a", run_dir)[1] == "resumed"
    record = json.loads((runs / "freeze.json").read_text())
    assert record["frozen"] is False and record["work_tree_clean"] is False
    assert record["resumes"][-1]["frozen"] is False
    assert any("notes.txt" in p for p in record["resumes"][-1]["dirty_paths"])
    b = fz.binding(run_dir)
    assert b["frozen"] is False and b["invocations"][-1]["frozen"] is False


def test_analysis_binding_records_rows_freeze_and_code(tmp_path, native):
    root = _repo(tmp_path)
    runs, run_dir = tmp_path / "runs", tmp_path / "runs/b/eval"
    rec = fz.build_record("eval", root=root)
    fz.bind_run(runs, rec, "b", run_dir)
    (run_dir / "rows.jsonl").write_text('{"seed": 210000}\n')
    got = fz.analysis_binding(run_dir / "rows.jsonl", root=root)
    assert got["freeze_fingerprint"] == rec["fingerprint"]
    assert got["analysis_code_digest"] == rec["analysis_code_digest"]
    assert len(got["rows_sha256"]) == 64
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose/rows.jsonl").write_text("{}\n")
    assert fz.analysis_binding(tmp_path / "loose/rows.jsonl")["freeze_fingerprint"] is None


def test_budgeted_e_needs_a_measured_peak_and_prices_unmeasured_cold_arms_as_e1(tmp_path):
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, e1_cpu_s=5.0)
    (runs / "e/dev/batches.jsonl").unlink()  # no measured peak resident memory
    e = pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)["experiments"]["e"]
    assert e["tier"] == "omit" and "peak RSS" in e["reason"]
    # Without a budget E runs alone and oal-mission admits workers by its own measured peak.
    assert pl.make_plan(runs, "eval", 20, None, mem_gib=64, root=root)["experiments"]["e"][
        "tier"
    ] == ("64x12")
    a = json.loads((runs / "e/dev/analysis.json").read_text())
    del a["cost"]["per_arm"]["E2-nominal-1.00"]  # no cold-start arm measured
    (runs / "e/dev/analysis.json").write_text(json.dumps(a))
    cost = pl.measured_cost(runs, "e")
    assert cost["cold_cpu_s"] == 5.0 and cost["cold_measured"] is False
    spec = pl.SPECS["e"]
    assert pl.tier_cpu_s(spec, spec.tiers[0], cost) == 64 * 12 * 5.0


def _budget_plan(tmp_path) -> dict:
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abcdef")
    _dev_costs(runs, e1_cpu_s=5.0)
    for x in "cdf":
        (runs / x / "dev").mkdir(parents=True, exist_ok=True)
        (runs / x / "dev/cost.json").write_text(json.dumps({"cpu_s_per_unit": 0.001}))
    return pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)


def test_run_all_launches_f_before_e_and_nothing_before_its_start(tmp_path):
    """The author's timeline at 20 threads. A 8, B 4 and F 8 start at 0; E (from
    minute 10) waits for threads inside its fixed window; C and D start at 45."""
    plan = _budget_plan(tmp_path)
    assert plan["order"] == ["a", "b", "f", "e", "c", "d"]
    th = {x: e["threads"] for x, e in plan["experiments"].items()}
    assert (th["a"], th["b"], th["f"], th["e"], th["c"], th["d"]) == (8, 4, 8, 8, 6, 6)
    pending = list(plan["order"])
    assert pl.launchable(plan, 0, pending, 0, 20) == ["a", "b", "f"]
    assert pl.launchable(plan, 9.9, ["e", "c", "d"], 0, 20) == []  # E not before minute 10
    assert pl.launchable(plan, 10, ["e", "c", "d"], 20, 20) == []  # E waits for threads
    assert pl.launchable(plan, 25, ["e", "c", "d"], 8, 20) == ["e"]  # A and B done
    assert pl.launchable(plan, 44, ["c", "d"], 8, 20) == []
    assert pl.launchable(plan, 45, ["c", "d"], 8, 20) == ["c", "d"]
    # E's window still ends at start + cap from the run's first start: 55 minutes.
    e = plan["experiments"]["e"]
    assert e["start_minutes"] + e["cap_minutes"] == 55
    # What the plan does not run is recorded at once, before its start offset, using no thread.
    plan["experiments"]["c"]["tier"] = "omit"
    plan["experiments"]["d"]["tier"] = "not run"
    assert pl.launchable(plan, 0, ["e", "c", "d"], 20, 20) == ["c", "d"]


def test_drop_order_last_fallbacks_as_written(tmp_path):
    """Drop order 3: D keeps trainer block 3101 only, "else checkpoint and stop" (never
    omitted); drop order 5: below the quarter tier F is "harness only"; C and E are omitted."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abcdef")
    _dev_costs(runs, e1_cpu_s=500.0)
    for x, unit in (("c", 1.0), ("d", 0.01), ("f", 60.0)):
        (runs / x / "dev").mkdir(parents=True, exist_ok=True)
        (runs / x / "dev/cost.json").write_text(json.dumps({"cpu_s_per_unit": unit}))
    exps = pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)["experiments"]
    d = exps["d"]
    assert d["tier"] == "1-block" and d["env"] == {"OAL_D_SEEDS": "3101"}
    assert d["projected_minutes"] > d["cap_minutes"] and "checkpoints at the cap" in d["reason"]
    assert exps["f"]["tier"] == "omit" and "harness check only" in exps["f"]["reason"]
    assert exps["c"]["tier"] == "omit" and "harness" not in exps["c"]["reason"]
    assert exps["e"]["tier"] == "omit"
    assert exps["a"]["tier"] == "full" and exps["b"]["tier"] == "full"  # protected


def test_run_all_resume_keeps_the_original_windows(tmp_path):
    """A resumed run_all counts every window from the run's first start (kept in
    start-dev.json), so A and B whose 25-minute windows have passed are not given new ones."""
    import shutil
    import time

    root = tmp_path / "root"
    prog = root / "experiments/program"
    prog.mkdir(parents=True)
    for name in ("common.sh", "run_all.sh"):
        shutil.copy(REPO / "experiments/program" / name, prog / name)
    (root / "python").symlink_to(REPO / "python")
    (prog / "freeze.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
    for x in "abcdef":
        (prog / f"run_{x}.sh").write_text(
            f'#!/usr/bin/env bash\necho "{x} $*" >>"$OAL_RUNS/launched"\n'
        )
    for p in prog.glob("*.sh"):
        p.chmod(0o755)
    runs = tmp_path / "out"
    (runs / "program").mkdir(parents=True)
    t0 = int(time.time()) - 30 * 60
    start = runs / "program/start-dev.json"
    start.write_text(json.dumps({"schema": "oal.program.start/1", "t0_epoch": t0}))
    env = {
        "PATH": "/usr/bin:/bin",
        "OAL_PYTHON": str(Path(__import__("sys").executable)),
        "OAL_RUNS": str(runs),
        "OAL_BIN": "/bin/true",
        "HOME": str(tmp_path),
    }
    r = subprocess.run(
        ["bash", str(prog / "run_all.sh"), "dev", "--workers", "4", "--budget-minutes", "120"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr
    assert "resuming: windows count from the first start" in r.stderr
    assert not (runs / "launched").exists(), (runs / "launched").read_text()
    steps = [json.loads(x) for x in (runs / "program/steps-dev.jsonl").read_text().splitlines()]
    by = {s["name"]: s for s in steps}
    for x in "ab":
        assert by[x]["status"] == "not run" and "window passed" in by[x]["reason"]
    for x in "cdef":  # no measured development cost: recorded at once, never waited for
        assert by[x]["status"] == "skipped", by[x]
    assert json.loads(start.read_text())["t0_epoch"] == t0
    # A development run whose whole budget has passed is over: the next one starts the clock.
    old = int(time.time()) - 200 * 60
    start.write_text(json.dumps({"schema": "oal.program.start/1", "t0_epoch": old}))
    (runs / "program/steps-dev.jsonl").unlink()
    r = subprocess.run(
        ["bash", str(prog / "run_all.sh"), "dev", "--workers", "4", "--budget-minutes", "120"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr
    assert "resuming" not in r.stderr
    assert sorted(x.split()[0] for x in (runs / "launched").read_text().splitlines()) == ["a", "b"]
    assert json.loads(start.read_text())["t0_epoch"] > old


def test_one_build_identity_for_every_runner(tmp_path, native):
    """The record holds the SHA-256 of every binary of the build (oal, oal-mission and C's
    oal-judgment), by the one definition D's pilot and C's analysis use too, and the frozen
    files include C's family and F's corpus configuration."""
    import hashlib

    from oal.program import freeze as fz
    from oal.rl import mixture

    root = _repo(tmp_path)
    d = tmp_path / "bin"
    d.mkdir()
    for name in fz.BINARIES:
        (d / name).write_bytes(f"bytes of {name}".encode())
    rec = fz.build_record("dev", root=root, oal_bin=d / "oal")
    want = {n: hashlib.sha256(f"bytes of {n}".encode()).hexdigest() for n in fz.BINARIES}
    assert rec["binaries_sha256"] == want == fz.build_identity(d / "oal")
    assert set(fz.BINARIES) == {"oal", "oal-mission", "oal-judgment"}
    src = mixture.ManifestSource.__init__.__code__.co_names
    assert "binary_sha256" in src  # D's build field is this definition, not its own
    for rel in ("scenarios/families/prereg-c-judgment.toml", "experiments/program/f_corpus.toml"):
        assert any(rel == f or rel.startswith(f + "/") for f in fz.FROZEN_FILES), rel


def test_the_native_module_is_identified_by_its_compiled_extension(tmp_path):
    """The package's ``__init__.py`` is the same shim in every build, so it cannot identify one:
    the freeze record, D's build fields and F's freeze all hash the compiled extension, by one
    definition, and a different build of the extension gives a different identity."""
    import hashlib

    pkg = tmp_path / "oal_engine"
    pkg.mkdir()
    init = pkg / "__init__.py"
    init.write_text("from .oal_engine import *\n")
    ext = pkg / "oal_engine.abi3.so"
    ext.write_bytes(b"build one")
    assert fz.native_extension(init) == ext
    one = fz.native_sha256(init)
    assert one == hashlib.sha256(b"build one").hexdigest()
    ext.write_bytes(b"build two")
    assert fz.native_sha256(init) != one
    ext.unlink()
    assert fz.native_sha256(init) is None


def test_the_record_and_d_hash_the_same_native_extension():
    oal_engine = pytest.importorskip("oal_engine", reason="native module not built")
    from oal.rl import pilot

    rec = fz.native_module()
    assert rec["sha256"] == fz.native_sha256(oal_engine.__file__)
    assert rec["sha256"] == pilot.module_fingerprint()["oal_engine_sha256"]
    assert rec["path"].endswith((".so", ".pyd"))


def test_the_evaluation_freeze_refuses_binaries_not_built_path_independently(
    tmp_path, native, monkeypatch
):
    """Program review F2: a build is identified by its binaries' SHA-256, which a path compiled
    in would tie to the checkout. The record names how the binaries were built, and an
    evaluation freeze refuses any build but program_build's (program_cargo_env)."""
    root = _repo(tmp_path)
    bins = tmp_path / "bin"
    bins.mkdir()
    for b in fz.BINARIES:
        (bins / b).write_text(f"built {b}")
    monkeypatch.delenv("OAL_BUILD_SCHEME", raising=False)
    with pytest.raises(fz.FreezeError, match="path-independent"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    monkeypatch.setenv("OAL_BUILD_SCHEME", "a plain cargo build")
    with pytest.raises(fz.FreezeError, match="path-independent"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert fz.build_record("dev", root=root, oal_bin=bins / "oal")["build_scheme"]
    monkeypatch.setenv("OAL_BUILD_SCHEME", fz.BUILD_SCHEME)
    monkeypatch.setattr(fz, "rust_toolchain", _pinned_toolchain)
    rec = fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert rec["frozen"] and rec["build_scheme"] == fz.BUILD_SCHEME
    assert set(rec["binaries_sha256"]) == set(fz.BINARIES)


def _pinned_toolchain(root=None, release="1.100.0"):
    return {
        "pinned_channel": "1.100.0",
        "rustc": {"version": f"rustc {release} (x)", "release": release, "host": "h"},
    }


def test_the_repository_pins_its_rust_toolchain():
    """Review finding: the binary pins of the frozen files reproduce only with rustc 1.100.0,
    and nothing pinned it. rust-toolchain.toml now does, with rustfmt and clippy, and the
    freeze record holds `rustc -vV` as run in the checkout."""
    import tomllib

    t = tomllib.loads((REPO / "rust-toolchain.toml").read_text())["toolchain"]
    assert t["channel"] == "1.100.0"
    assert {"rustfmt", "clippy"} <= set(t["components"])
    assert fz.pinned_channel(REPO) == "1.100.0"
    got = fz.rust_toolchain(REPO)
    assert got["pinned_channel"] == "1.100.0"
    if got["rustc"] is not None:  # rustc on PATH: rustup honours the file in the checkout
        assert got["rustc"]["release"] == "1.100.0" and got["rustc"]["commit-hash"]


def test_the_freeze_records_rustc_and_refuses_another_release_for_eval(
    tmp_path, native, monkeypatch
):
    root = _repo(tmp_path)
    bins = tmp_path / "bin"
    bins.mkdir()
    for b in fz.BINARIES:
        (bins / b).write_text(f"built {b}")
    monkeypatch.setenv("OAL_BUILD_SCHEME", fz.BUILD_SCHEME)
    monkeypatch.setattr(fz, "rust_toolchain", lambda root=None: _pinned_toolchain(root, "1.99.0"))
    with pytest.raises(fz.FreezeError, match="pinned Rust toolchain"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    monkeypatch.setattr(fz, "rust_toolchain", lambda root=None: {"pinned_channel": "1.100.0",
                                                                  "rustc": None})
    with pytest.raises(fz.FreezeError, match="pinned Rust toolchain"):
        fz.build_record("eval", root=root, oal_bin=bins / "oal")
    # A development record keeps whatever it found, and every record holds it.
    dev = fz.build_record("dev", root=root, oal_bin=bins / "oal")
    assert dev["rust_toolchain"] == {"pinned_channel": "1.100.0", "rustc": None}
    monkeypatch.setattr(fz, "rust_toolchain", _pinned_toolchain)
    rec = fz.build_record("eval", root=root, oal_bin=bins / "oal")
    assert rec["rust_toolchain"]["rustc"]["release"] == "1.100.0"
    # The toolchain is part of the fingerprint: another compiler is another build.
    monkeypatch.setattr(
        fz, "rust_toolchain", lambda root=None: {**_pinned_toolchain(), "rustc": {"release": "x"}}
    )
    assert fz.build_record("dev", root=root, oal_bin=bins / "oal")["fingerprint"] != rec[
        "fingerprint"
    ]


def test_the_plan_projects_c_as_cs_own_projection_does(tmp_path):
    """Program review F4: C's demonstrations, R*age runs and serial training do not shrink with
    the tier, and training does not speed up with threads. The plan used to fold them into a
    per-episode rate divided by C's threads, so it accepted 1,024 parents for a C that its own
    projection puts over the 60-minute cap. Every number here is a synthetic fixture."""
    from oal.program import c_judgment as cj

    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abec")
    proj = {
        "cpu_s_per_episode": 0.01,
        "episode_runs_fixed": 77120.0,
        "episode_runs_per_eval_parent": 120.0,
        "episode_runs_full": 200000,
        "training_s_full_serial": 2700.0,
        "python_s_full": 0.0,
    }
    c = runs / "c" / "dev"
    c.mkdir(parents=True)
    c.joinpath("analysis.json").write_text(
        json.dumps({"schema": "oal.program.c/1", "projection": proj})
    )
    plan = pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)["experiments"]["c"]
    assert plan["threads"] == 6 and plan["cap_minutes"] == 60
    # C's own projection: 1,024 parents take (200,000 x 0.01 / 6 + 2,700) s x 1.2 = 60.7 min.
    full = cj.projected_wall_s(proj, 1024, 6) * pl.HEADROOM / 60
    assert full == pytest.approx((200000 * 0.01 / 6 + 2700) * 1.2 / 60)
    assert full > plan["cap_minutes"]
    assert plan["tier"] == "512-parents" and plan["env"]["OAL_C_PARENTS"] == "512"
    assert plan["projected_minutes"] == pytest.approx(
        cj.projected_wall_s(proj, 512, 6) * pl.HEADROOM / 60, abs=0.01
    )
    assert plan["projected_minutes"] <= plan["cap_minutes"]
    # The tier's projection is C's own for every tier and thread count.
    cost = pl.measured_cost(runs, "c")
    for t in pl.SPECS["c"].tiers:
        n = int(t.env["OAL_C_PARENTS"])
        for threads in (1, 6, 20):
            assert pl.tier_minutes(pl.SPECS["c"], t, cost, threads) == pytest.approx(
                cj.projected_wall_s(proj, n, threads) * pl.HEADROOM / 60
            )
    # Training alone over the cap leaves no tier: C is omitted, never started to be killed.
    over = {**proj, "training_s_full_serial": 3100.0}
    c.joinpath("analysis.json").write_text(
        json.dumps({"schema": "oal.program.c/1", "projection": over})
    )
    plan = pl.make_plan(runs, "eval", 20, 120, mem_gib=64, root=root)["experiments"]["c"]
    assert plan["tier"] == "omit"
