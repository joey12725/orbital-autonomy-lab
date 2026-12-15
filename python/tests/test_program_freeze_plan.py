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
    e.joinpath("batches.jsonl").write_text(
        json.dumps({"peak_rss_mib": rss_mib * workers, "workers": workers, "arms_run": 12}) + "\n"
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
