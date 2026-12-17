"""The run plan (oal.program.plan), its launcher (oal.program.launch) and run_all.sh under
ruling G of docs/amendments-before-freeze.md (the uncapped sequential plan, retries,
dependencies, the documented contingency and its drop order) and ruling E (E's tier fixed once
at its launch). Every cost, row and time here is a synthetic test fixture; no engine runs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

from oal.program import c_judgment as cj
from oal.program import launch as ln
from oal.program import plan as pl

REPO = Path(__file__).resolve().parents[2]
PROGRAM = REPO / "experiments" / "program"
_HOST_ENV = {k: v for k, v in os.environ.items() if k not in ("OAL_RUNS", "OAL_BIN")}


def _dev_costs(
    runs: Path,
    e1_cpu_s: float = 30.0,
    *,
    cold_cpu_s: float | None = 1.0,
    rss_mib: float = 3000.0,
    workers: int = 3,
    analysis_s: float | None = 30.0,
    a_s: float = 0.01,
    b_s: float = 0.002,
) -> None:
    """Development records in the shapes the real writers produce (a_rules, b_gaps,
    e_mission, oal-mission's batches.jsonl)."""
    a = runs / "a/dev/analysis"
    a.mkdir(parents=True, exist_ok=True)
    a.joinpath("summary.json").write_text(
        json.dumps({"cost": {"worker_seconds_per_scored_row": a_s}})
    )
    b = runs / "b/dev/report"
    b.mkdir(parents=True, exist_ok=True)
    b.joinpath("summary.json").write_text(
        json.dumps({"throughput_measured": {"cpu_s_per_episode": b_s}})
    )
    e = runs / "e/dev"
    e.mkdir(parents=True, exist_ok=True)
    per_arm = {"E1-nominal-1.00": {"cpu_s_mean": e1_cpu_s, "cpu_s_max": e1_cpu_s}}
    if cold_cpu_s is not None:
        per_arm["E2-nominal-1.00"] = {"cpu_s_mean": cold_cpu_s, "cpu_s_max": cold_cpu_s}
    cost: dict = {"per_arm": per_arm}
    if analysis_s is not None:
        cost["analysis_wall_s"] = analysis_s
    e.joinpath("analysis.json").write_text(
        json.dumps({"periodic": {}, "unconditional": {}, "cost": cost})
    )
    batch = {"peak_rss_mib": rss_mib * workers, "workers_admitted": workers, "arms_run": 12}
    e.joinpath("batches.jsonl").write_text(
        json.dumps({**batch, "workers_requested": workers, "per_arm_peak_mib": rss_mib}) + "\n"
    )


# A's and B's development cost per unit in the contingency tests whose later study's window
# must hold the launch overhead before it: their windows (about 11 s and 6 s at twenty threads,
# with the headroom) are the slack. At 0.00025 s the slack was about 3 s, and a loaded host
# (load 16 to 20 on 24 CPUs) spent it before D's or E's launch.
WINDOW_SLACK_S = 0.001


def _cost_json(runs: Path, letter: str, cpu_s_per_unit: float) -> None:
    d = runs / letter / "dev"
    d.mkdir(parents=True, exist_ok=True)
    d.joinpath("cost.json").write_text(json.dumps({"cpu_s_per_unit": cpu_s_per_unit}))


def _root_with_runners(tmp_path: Path, letters="abcdef") -> Path:
    root = tmp_path / "root"
    (root / "experiments/program").mkdir(parents=True, exist_ok=True)
    for x in letters:
        (root / f"experiments/program/run_{x}.sh").write_text("")
    return root


# ----------------------------------------------------------------------------- registered


def test_the_registered_plan_is_uncapped_sequential_and_at_full_allocation(tmp_path):
    """Ruling G: one uncapped sequential plan, A, B, F, E, C, D, each at its full tier, with
    no outer timeout and no implicit trainer deadline, however expensive development made each
    study look; at most 20 threads, E at most 8; entry gates per study and C after F."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, e1_cpu_s=5000.0)  # an E far over any old window
    for x, unit in (("c", 10.0), ("d", 1.0), ("f", 100.0)):
        _cost_json(runs, x, unit)
    plan = pl.make_plan(runs, "eval", 20, mem_gib=64, root=root)
    assert plan["schema"] == "oal.program.plan/3" and plan["kind"] == "registered"
    assert plan["order"] == ["a", "b", "f", "e", "c", "d"]
    assert plan["uncapped"] is True
    assert plan["outer_timeout"] is None and plan["trainer_deadline"] is None
    assert plan["retries"]["max"] == 2 and "identical inputs" in plan["retries"]["of"]
    assert plan["thread_ceiling"] == 20 and plan["host_reserve_gib"] == 5.0
    exps = plan["experiments"]
    assert {x: e["tier"] for x, e in exps.items()} == {
        "a": "full",
        "b": "full",
        "f": "full",
        "e": "64x12",
        "c": "1024-parents",
        "d": "3-blocks",
    }
    assert exps["f"]["env"] == {"OAL_F_QUOTAS": "3584/768/768/512"}
    assert exps["d"]["env"] == {"OAL_D_SEEDS": "3101,3102,3103"}
    for e in exps.values():
        assert "cap_minutes" not in e and "start_minutes" not in e and "window_end_epoch" not in e
        assert e["thread_total"] <= 20 and "over_thread_ceiling" not in e
        assert e["reason"] == "registered full allocation, uncapped"
    th = {x: e["threads"] for x, e in exps.items()}
    assert th == {"a": 20, "b": 20, "f": 20, "e": 8, "c": 12, "d": 6}
    # Ruling G's ceiling read literally: every configured pool counts, idle or busy. D: three
    # trainers x (2 torch + 2 step + 1 + 1 manifest) and the orchestrator's 2 torch threads.
    from oal.rl import pilot

    assert exps["d"]["thread_total"] == 20 == pilot.thread_layout()["total"]
    # C's twelve evaluation workers beside its eight-thread torch pool; F's dry run (two
    # processes x three threads) after its generation.
    assert exps["c"]["thread_total"] == 20 and exps["c"]["pools"]["OMP_NUM_THREADS"] == "8"
    assert exps["f"]["thread_total"] == 20
    # A cap below a planned study's layout is refused, naming the study and its need.
    with pytest.raises(ValueError, match="D's configured pools sum to 20 threads, above --workers"):
        pl.make_plan(runs, "dev", 19, mem_gib=64, root=root)
    no_d = _root_with_runners(tmp_path / "no_d", "abcef")
    with pytest.raises(
        ValueError, match="F's configured pools sum to 6 threads, above --workers 4"
    ):
        pl.make_plan(runs, "dev", 4, mem_gib=64, root=no_d)
    small = pl.make_plan(
        runs, "dev", 4, mem_gib=64, root=_root_with_runners(tmp_path / "s", "abce")
    )
    small = small["experiments"]
    assert small["c"]["threads"] == 2 and small["c"]["thread_total"] == 4
    assert small["a"]["thread_total"] == 4 and small["e"]["threads"] == 4
    assert small["d"]["tier"] == small["f"]["tier"] == "not run"
    assert exps["a"]["pools"]["OMP_NUM_THREADS"] == "1" == exps["f"]["pools"]["RAYON_NUM_THREADS"]
    assert exps["c"]["pools"]["OMP_NUM_THREADS"] == "8"
    assert exps["d"]["pools"]["OMP_NUM_THREADS"] == "2"
    assert exps["c"]["gates"] == ["G0", "G3", "G4"] and exps["c"]["depends_on"] == ["f"]
    assert exps["e"]["gates"] == ["G0", "G5"] and exps["a"]["depends_on"] == []
    # The frozen development costs, for a contingency only.
    assert exps["e"]["measured"]["solo_arm_cpu_s"] == 5000.0
    assert exps["e"]["measured"]["analysis_wall_s"] == 30.0
    assert exps["e"]["memory"]["host_reserve_gib"] == 5.0
    with pytest.raises(ValueError, match="thread ceiling"):
        pl.make_plan(runs, "eval", 21, mem_gib=64, root=root)
    # Without measured costs the registered plan is still full: nothing is sized from them.
    bare = pl.make_plan(tmp_path / "bare", "eval", 20, mem_gib=64, root=root)["experiments"]
    assert [bare[x]["tier"] for x in pl.ORDER] == [
        "full",
        "full",
        "full",
        "64x12",
        "1024-parents",
        "3-blocks",
    ]


def test_the_evaluation_plan_precedes_the_first_scored_row(tmp_path):
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abe")
    plan = pl.make_plan(runs, "eval", 8, mem_gib=64, root=root)
    assert pl.write_plan(runs, plan) == (runs / "plan.json", "written")
    assert pl.write_plan(runs, pl.make_plan(runs, "eval", 20, root=root))[1] == "kept"
    (runs / "plan.json").unlink()
    d = runs / "a/eval"
    d.mkdir(parents=True)
    d.joinpath("rows.jsonl").write_text('{"seed": 100000}\n')
    with pytest.raises(pl.PlanError, match="precede the first scored row"):
        pl.write_plan(runs, plan)


# ----------------------------------------------------------------------------- contingency


def _full_plan(tmp_path: Path, **costs) -> dict:
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, **costs)
    for x, unit in (("c", 0.01), ("d", 0.0001), ("f", 0.5)):
        _cost_json(runs, x, unit)
    return pl.make_plan(runs, "eval", 20, mem_gib=64, root=root)


def _minutes(plan: dict, x: str, tier: str) -> float:
    e = plan["experiments"][x]
    t = next(t for t in pl.SPECS[x].tiers if t.name == tier)
    if x == "e":
        return pl.e_tier_minutes(t, e["measured"], e["threads"])
    return pl.tier_minutes(pl.SPECS[x], t, e["measured"], e["threads"]) + (
        pl.D_RESERVE_MINUTES if x == "d" else 0.0
    )


def test_a_contingency_needs_a_documented_constraint(tmp_path):
    """Ruling G: only a documented loss of resources independent of outcomes activates the
    drop order; a budget alone is refused."""
    plan = _full_plan(tmp_path)
    for bad in ("", "   "):
        with pytest.raises(pl.PlanError, match="documented loss of resources"):
            pl.make_contingency(plan, budget_minutes=60, constraint=bad, started_=[])
    with pytest.raises(pl.PlanError, match="positive"):
        pl.make_contingency(plan, budget_minutes=0, constraint="host reclaimed", started_=[])


def test_the_drop_order_reduces_unstarted_work_e_then_d_then_c_then_f(tmp_path):
    """Ruling G's drop order on unstarted work, from the frozen costs: E to six E1 arms and
    then the two nominal arms, D to blocks 3101-3102 and then 3101, C to 512 and then 256
    parents, F to half and then quarter quotas; reduced F blocks C; then studies are omitted.
    A and B are never reduced."""
    plan = _full_plan(tmp_path)
    m = {x: {t.name: _minutes(plan, x, t.name) for t in pl.SPECS[x].tiers} for x in "abfecd"}
    full = sum(m[x][pl.SPECS[x].tiers[0].name] for x in "abfecd")
    roomy = pl.make_contingency(plan, budget_minutes=full + 1, constraint="x", started_=[])
    assert roomy["drop_steps_applied"] == [] and roomy["fits"]
    assert {x: e["tier"] for x, e in roomy["experiments"].items()} == {
        x: plan["experiments"][x]["tier"] for x in "abfecd"
    }
    # Just short of the full projection: E's six E1 arms come off first, nothing else.
    budget = full - m["e"]["64x12"] + m["e"]["64x6-E1"] + 0.01
    c1 = pl.make_contingency(plan, budget_minutes=budget, constraint="x", started_=[])
    assert c1["drop_steps_applied"] == ["E to 64x6-E1"]
    assert c1["experiments"]["e"]["env"] == {"OAL_E_ARMS": pl.E_ARMS_E1}
    assert c1["experiments"]["d"]["tier"] == "3-blocks"
    # After E is at its smallest tier, D comes next.
    budget = full - m["e"]["64x12"] + m["e"]["64x2-nominal"] - m["d"]["3-blocks"]
    budget += m["d"]["2-blocks"] + 0.01
    c2 = pl.make_contingency(plan, budget_minutes=budget, constraint="x", started_=[])
    assert c2["drop_steps_applied"] == ["E to 64x6-E1", "E to 64x2-nominal", "D to 2-blocks"]
    assert c2["experiments"]["d"]["env"] == {"OAL_D_SEEDS": "3101,3102"}
    assert c2["experiments"]["c"]["tier"] == "1024-parents"
    # Nothing fits but A and B: every step, then omissions; reduced F blocks C on the way.
    tiny = pl.make_contingency(
        plan, budget_minutes=m["a"]["full"] + m["b"]["full"], constraint="x", started_=[]
    )
    assert tiny["drop_steps_applied"][:7] == [
        "E to 64x6-E1",
        "E to 64x2-nominal",
        "D to 2-blocks",
        "D to 1-block",
        "C to 512-parents",
        "C to 256-parents",
        "F to half",
    ]
    exps = tiny["experiments"]
    assert exps["a"]["tier"] == exps["b"]["tier"] == "full"
    assert exps["c"]["tier"] == "omit" and "reduced F blocks C" in exps["c"]["reason"]
    assert all(exps[x]["tier"] == "omit" for x in "edf")
    assert tiny["optional_work"].startswith("none scheduled")


def test_a_started_study_keeps_its_tier_and_protected_studies_run_to_the_window_end(tmp_path):
    """The drop order touches unstarted work only; A and B may run to the end of the window;
    every other unstarted study gets a sequential window in the registered order."""
    plan = _full_plan(tmp_path)
    t0 = 1_000_000.0
    c = pl.make_contingency(
        plan, budget_minutes=1.0, constraint="x", started_=["a", "b", "f"], now=t0
    )
    assert set(c["experiments"]) == {"e", "c", "d"}  # started studies are untouched
    assert c["unchanged"] == ["a", "b", "f"]
    assert c["end_epoch"] == t0 + 60
    roomy = pl.make_contingency(plan, budget_minutes=10_000, constraint="x", started_=[], now=t0)
    ex = roomy["experiments"]
    assert ex["a"]["window_end_epoch"] == ex["b"]["window_end_epoch"] == roomy["end_epoch"]
    ends = [ex[x]["window_end_epoch"] for x in ("f", "e", "c", "d")]
    assert ends == sorted(ends) and ends[-1] <= roomy["end_epoch"]
    m = {x: _minutes(plan, x, plan["experiments"][x]["tier"]) for x in "abfe"}
    assert ex["e"]["window_end_epoch"] == pytest.approx(t0 + 60 * sum(m.values()), abs=0.01)
    assert roomy["costs"].startswith("the registered plan's frozen development costs")


def test_an_unmeasured_cost_is_never_sized(tmp_path):
    """A study whose frozen cost is missing cannot be sized in a contingency, so it is omitted
    (never a guess); E without a measured analysis time likewise; a protected study without a
    cost runs to the end of the window and leaves nothing to the others."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    _dev_costs(runs, analysis_s=None)
    plan = pl.make_plan(runs, "eval", 20, mem_gib=64, root=root)
    c = pl.make_contingency(plan, budget_minutes=10_000, constraint="x", started_=[])
    for x in "ecdf":
        assert c["experiments"][x]["tier"] == "omit", x
        assert "unmeasured cost is never zero" in c["experiments"][x]["reason"]
    assert c["experiments"]["a"]["tier"] == "full"
    bare = pl.make_plan(tmp_path / "bare", "eval", 20, mem_gib=64, root=root)
    c = pl.make_contingency(bare, budget_minutes=10_000, constraint="x", started_=[])
    assert c["experiments"]["a"]["tier"] == c["experiments"]["b"]["tier"] == "full"
    assert not c["fits"] or all(c["experiments"][x]["tier"] == "omit" for x in "fecd")


def test_a_development_cost_carries_the_hosts_load_and_a_loaded_one_is_warned_of(tmp_path, capsys):
    """A development cost measured while the host was loaded beyond its CPUs (C's projection
    went from 2.7 to 27 minutes under contention) was frozen into the plan with no record of
    the load. The launcher records the sampled load and the CPU count on each end row; the plan
    carries them beside each cost and warns of a loaded one. It refuses nothing."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    row = ln.launch(["true"], steps=runs / "steps-dev.jsonl", name="d", threads=1, tier="t")
    assert row["host_cpus"] == os.cpu_count() and "host_load_1m_max_sampled" in row
    _dev_costs(runs)
    for x, unit in (("c", 10.0), ("d", 1.0), ("f", 100.0)):
        _cost_json(runs, x, unit)
    rows = [
        {"name": "c", "status": "done", "host_load_1m_max_sampled": 40.0, "host_cpus": 24},
        {"name": "e@2-parents", "status": "done", "host_load_1m_max_sampled": 3.0, "host_cpus": 24},
        {"name": "a", "status": "failed", "host_load_1m_max_sampled": 90.0, "host_cpus": 24},
    ]
    with (runs / "steps-dev.jsonl").open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    plan = pl.make_plan(runs, "eval", 20, mem_gib=64, root=root)
    exps = plan["experiments"]
    assert exps["c"]["measured"]["host_load"] == {
        "load_1m_max_sampled": 40.0,
        "cpus": 24,
        "loaded": True,
    }
    assert exps["e"]["measured"]["host_load"]["loaded"] is False
    assert exps["d"]["measured"]["host_load"]["cpus"] == os.cpu_count()
    # Only a done launch measured the cost: A's failed one is no record of its load.
    assert exps["a"]["measured"]["host_load"] is None
    assert len(plan["warnings"]) == 1 and plan["warnings"][0].startswith(
        "C's development cost was measured at a 1-minute load of 40.0 on 24 CPUs"
    )
    # Warned, never refused: the plan is written and make exits 0.
    capsys.readouterr()
    args = ["make", "--mode", "dev", "--runs", str(runs), "--workers", "20"]
    with mock.patch.object(pl, "mem_available_gib", return_value=64.0):
        assert pl.main(args) == 0
    assert (
        "warning: C's development cost was measured at a 1-minute load" in capsys.readouterr().err
    )
    assert pl._json(pl.plan_path(runs, "dev"))["warnings"] == plan["warnings"]


def test_the_contingency_uses_cs_own_projection(tmp_path):
    """Program review F4, kept under the contingency: C's demonstrations, R*age runs and serial
    training do not shrink with the tier, and training does not speed up with threads, so the
    tier's projection is C's own (c_judgment.projected_wall_s) for every tier and thread
    count, and C drops to 512 parents only when the full tier does not fit after E and D."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abc")
    _dev_costs(runs)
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
    plan = pl.make_plan(runs, "eval", 12, mem_gib=64, root=root)
    assert plan["experiments"]["c"]["threads"] == 6  # six workers beside a torch pool of six
    cost = plan["experiments"]["c"]["measured"]
    for t in pl.SPECS["c"].tiers:
        n = int(t.env["OAL_C_PARENTS"])
        for threads in (1, 6, 20):
            assert pl.tier_minutes(pl.SPECS["c"], t, cost, threads) == pytest.approx(
                cj.projected_wall_s(proj, n, threads) * pl.HEADROOM / 60
            )
    full = cj.projected_wall_s(proj, 1024, 6) * pl.HEADROOM / 60
    half = cj.projected_wall_s(proj, 512, 6) * pl.HEADROOM / 60
    ab = _minutes(plan, "a", "full") + _minutes(plan, "b", "full")
    got = pl.make_contingency(
        plan, budget_minutes=ab + (full + half) / 2, constraint="x", started_=[]
    )
    assert got["experiments"]["c"]["tier"] == "512-parents"
    assert got["experiments"]["c"]["projected_minutes"] == pytest.approx(half, abs=0.01)
    assert got["drop_steps_applied"] == ["C to 512-parents"]  # E and D are not run here


# ----------------------------------------------------------------------------- ruling E


def _contingency_runs(tmp_path: Path, budget_minutes: float, now: float, **costs) -> Path:
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abe")
    _dev_costs(runs, **costs)
    plan = pl.make_plan(runs, "dev", 20, mem_gib=64, root=root)
    pl.write_plan(runs, plan)
    pl.write_contingency(
        runs,
        pl.make_contingency(
            plan, budget_minutes=budget_minutes, constraint="x", started_=[], now=now
        ),
    )
    return runs


def test_e_without_a_contingency_keeps_its_registered_tier_however_late(tmp_path):
    """Ruling E: with the uncapped plan, lateness has no effect."""
    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abe")
    _dev_costs(runs)
    pl.write_plan(runs, pl.make_plan(runs, "dev", 20, mem_gib=64, root=root))
    rec = pl.e_launch(runs, "dev", now=time.time() + 10**7, mem_gib=0.0)
    assert rec["tier"] == "64x12" and rec["arms"] == "all"
    assert "lateness has no effect" in rec["reason"] and "calculation" not in rec
    assert json.loads(pl.e_lock_path(runs, "dev").read_text()) == rec


def test_e_is_reduced_once_at_its_launch_from_the_window_left_and_locked(tmp_path):
    """Ruling E in a contingency: the window's original end minus the actual launch time,
    against the frozen warm and cold costs, the memory-admitted workers, the serial solo arm
    and the analysis with 20% headroom, downward from the planned tier, then omit. Recorded,
    locked, and never recomputed on resume."""
    t0 = 2_000_000.0
    costs = {"e1_cpu_s": 30.0, "cold_cpu_s": 30.0, "rss_mib": 1.0, "analysis_s": 30.0}
    runs = _contingency_runs(tmp_path, 10_000, t0, **costs)
    plan = json.loads(pl.plan_path(runs, "dev").read_text())
    e = plan["experiments"]["e"]
    m = {t.name: pl.e_tier_minutes(t, e["measured"], 8) for t in pl.SPECS["e"].tiers}
    # 64x12: (64 x 12 x 30 / 8 + 30 + 30) x 1.2 / 60 = 58.8 minutes
    assert m["64x12"] == pytest.approx((64 * 12 * 30 / 8 + 60) * 1.2 / 60)
    end = json.loads(pl.contingency_path(runs, "dev").read_text())["experiments"]["e"][
        "window_end_epoch"
    ]
    late = end - 60 * (m["64x6-E1"] + 1)  # launched late: 64 x 12 no longer fits
    rec = pl.e_launch(runs, "dev", now=late, mem_gib=64)
    assert rec["tier"] == "64x6-E1" and rec["arms"] == pl.E_ARMS_E1
    calc = rec["calculation"]
    assert calc["remaining_minutes"] == pytest.approx(m["64x6-E1"] + 1, abs=0.01)
    assert calc["workers"] == 8 and calc["memory"]["host_reserve_gib"] == 5.0
    assert [t["tier"] for t in calc["tiers_tried"]] == ["64x12", "64x6-E1"]
    assert calc["frozen_costs"]["analysis_wall_s"] == 30.0
    # Locked: a resume later, with less time left, never recomputes or shrinks it.
    again = pl.e_launch(runs, "dev", now=end - 1, mem_gib=64)
    assert again == rec
    # Later launches choose the two nominal arms, then omit.
    for left, want in ((m["64x2-nominal"] + 0.5, "64x2-nominal"), (1.0, "omit")):
        pl.e_lock_path(runs, "dev").unlink()
        got = pl.e_launch(runs, "dev", now=end - 60 * left, mem_gib=64)
        assert got["tier"] == want, (left, got)
    assert got["arms"] is None


def test_e_memory_admission_and_arms_already_run(tmp_path):
    """E's workers at launch: (available - 5 GiB - concurrent demand) / measured peak, at most
    eight; none without a measured peak; and an E that already ran arms without a lock keeps
    its planned tier (never shrunk after an arm)."""
    assert pl.e_workers_that_fit(1024.0, 64.0, 0.0) == 8
    assert pl.e_workers_that_fit(1024.0, 7.5, 0.0) == 2
    assert pl.e_workers_that_fit(1024.0, 7.5, 1.0) == 1
    assert pl.e_workers_that_fit(1024.0, 5.5, 0.0) == 0
    assert pl.e_workers_that_fit(None, 64.0, 0.0) == 0
    t0 = 3_000_000.0
    runs = _contingency_runs(tmp_path, 10_000, t0, rss_mib=3072.0)
    rec = pl.e_launch(runs, "dev", now=t0, mem_gib=5.5)
    assert rec["tier"] == "omit" and rec["calculation"]["workers"] == 0
    pl.e_lock_path(runs, "dev").unlink()
    rows = runs / "e" / "dev" / "rows.jsonl"
    rows.write_text('{"seed": 500000, "arm": "E1-nominal-1.00"}\n')
    rec = pl.e_launch(runs, "dev", now=t0 + 10**6, mem_gib=5.5)
    assert rec["tier"] == "64x12" and "never shrunk after an arm" in rec["reason"]


def test_an_unmeasured_cold_start_cost_is_priced_as_an_e1_arm(tmp_path):
    runs = tmp_path / "runs"
    _dev_costs(runs, e1_cpu_s=5.0, cold_cpu_s=None)
    cost = pl.measured_cost(runs, "e")
    assert cost["cold_cpu_s"] == 5.0 and cost["cold_measured"] is False
    spec = pl.SPECS["e"]
    assert pl.tier_cpu_s(spec, spec.tiers[0], cost) == 64 * 12 * 5.0


# ----------------------------------------------------------------------------- launch


def _steps(path: Path, *, started: bool = False) -> list[dict]:
    """The measured step rows (or, with ``started``, the launcher's ``started`` lines)."""
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return [r for r in rows if (r.get("status") == "started") == started]


def test_an_infrastructure_failure_is_retried_twice_with_identical_inputs(tmp_path):
    """Ruling G: at most two retries of an infrastructure failure, the same command each time;
    every attempt is recorded with its time, CPU and memory."""
    count = tmp_path / "count"
    script = tmp_path / "flaky.sh"
    script.write_text(
        f'#!/bin/sh\necho "$*" >> "{count}"\n'
        f'[ "$(wc -l < "{count}")" -ge "$1" ] && exit 0\nkill -9 $$\n'
    )
    script.chmod(0o755)
    steps = tmp_path / "steps.jsonl"
    row = ln.launch([str(script), "3", "same"], steps=steps, name="f", threads=4, tier="full")
    assert row["status"] == "done" and row["restarts"] == 2
    assert [a["classification"] for a in row["attempts"]] == [
        "infrastructure failure",
        "infrastructure failure",
        "done",
    ]
    assert count.read_text().splitlines() == ["3 same"] * 3  # identical inputs
    for k in ("cpu_s", "peak_rss_mib_process", "peak_rss_mib_tree_sampled", "wall_s"):
        assert row[k] is not None, k
    assert row["failures"] == ["infrastructure failure", "infrastructure failure"]
    count.unlink()
    row = ln.launch([str(script), "9", "same"], steps=steps, name="f", threads=4, tier="full")
    assert row["status"] == "failed" and len(row["attempts"]) == 3  # never a third retry
    assert len(_steps(steps)) == 2
    assert list(_steps(steps)[0])[:2] == ["name", "exit"]  # run_all.sh's done_before
    assert [r["name"] for r in _steps(steps, started=True)] == ["f", "f"]  # one per launch


@pytest.mark.parametrize(("code", "cls"), [(2, "refused"), (3, "blocked")])
def test_a_refusal_or_a_blocked_check_is_never_retried(tmp_path, code, cls):
    steps = tmp_path / "steps.jsonl"
    row = ln.launch(["sh", "-c", f"exit {code}"], steps=steps, name="c", threads=1, tier="t")
    assert row["classification"] == cls and len(row["attempts"]) == 1
    assert row["status"] == "failed" and row["exit"] == code


def test_a_window_ends_an_attempt_through_a_real_timeout_and_is_not_retried(tmp_path):
    steps = tmp_path / "steps.jsonl"
    row = ln.launch(
        ["sleep", "30"], steps=steps, name="e", threads=1, tier="t", until=time.time() + 1.5
    )
    assert row["classification"] == "capped" and len(row["attempts"]) == 1
    assert row["wall_s"] < 20
    row = ln.launch(["true"], steps=steps, name="e", threads=1, tier="t", until=time.time() - 1)
    assert row["status"] == "not run" and "window passed" in row["reason"]
    assert ln.classify(124, windowed=False, window_over=False) == "infrastructure failure"
    assert ln.classify(130, windowed=False, window_over=False) == "interrupted"


# ----------------------------------------------------------------------------- run_all.sh


def _python_with(root: Path, modules: dict[str, str]) -> None:
    """``root/python``: this checkout's python/ with stand-ins for some ``oal.program`` modules
    (by file name), every other file a symlink to the real one."""
    py = root / "python"
    py.mkdir()
    for e in (REPO / "python").iterdir():
        if e.name != "oal":
            (py / e.name).symlink_to(e)
    (py / "oal").mkdir()
    for e in (REPO / "python/oal").iterdir():
        if e.name != "program":
            (py / "oal" / e.name).symlink_to(e)
    (py / "oal/program").mkdir()
    for e in (REPO / "python/oal/program").iterdir():
        if e.name not in modules and e.name != "__pycache__":
            (py / "oal/program" / e.name).symlink_to(e)
    for name, text in modules.items():
        (py / "oal/program" / name).write_text(text)


def _tree(
    tmp_path: Path,
    runners="abcdef",
    body: dict[str, str] | None = None,
    modules: dict[str, str] | None = None,
) -> Path:
    """A copy of run_all.sh and common.sh beside stand-in runners that record how they were
    called and whether a `timeout` is their parent."""
    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    prog.mkdir(parents=True)
    for name in ("run_all.sh", "common.sh"):
        shutil.copy(PROGRAM / name, prog / name)
    if modules:
        _python_with(root, modules)
    else:
        (root / "python").symlink_to(REPO / "python")
    calls = tmp_path / "calls.log"
    for x in runners:
        extra = (body or {}).get(x, "")
        (prog / f"run_{x}.sh").write_text(
            "#!/bin/sh\n"
            f'echo "$(basename "$0") $* parent=$(cat /proc/$PPID/comm)" >> "{calls}"\n'
            f"{extra}\n"
        )
    # A stand-in freeze: one record of this fixture's build, as freeze.sh writes it.
    (prog / "freeze.sh").write_text(
        "#!/bin/sh\n"
        'r="$OAL_RUNS/program"; mkdir -p "$r"\n'
        'f="$r/freeze.json"; [ "$1" = dev ] && f="$r/freeze-dev.json"\n'
        f"echo '{json.dumps(FREEZE)}' > \"$f\"\n"
    )
    # Stand-ins for cargo and maturin: run_all.sh always builds (program_build) and always
    # loads this tree's private native module (program_native).
    fake = root / "fakebin"
    fake.mkdir()
    (fake / "cargo").write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        'for b in oal oal-mission oal-judgment; do echo x > "$CARGO_TARGET_DIR/release/$b"; done\n'
    )
    (fake / "maturin").write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'x = 1\\n')\n"
    )
    for p in [*prog.glob("*.sh"), *fake.iterdir()]:
        p.chmod(0o755)
    return root


# The stand-in freeze record and a complete gates record bound to it.
FREEZE = {"fingerprint": "fp-fixture", "native_module_sha256": "m-fixture", "git_revision": "r"}


def _gates_record(prog: Path, gates: dict, **extra) -> None:
    rec = {
        "complete": True,
        "freeze_fingerprint": FREEZE["fingerprint"],
        "native_module_sha256": FREEZE["native_module_sha256"],
        "gates": gates,
        **extra,
    }
    (prog / "gates.json").write_text(json.dumps(rec))


def _run_all(root: Path, runs: Path, *args: str, env: dict | None = None):
    return subprocess.run(
        ["bash", str(root / "experiments/program/run_all.sh"), *args],
        capture_output=True,
        text=True,
        env={
            **{k: v for k, v in _HOST_ENV.items() if k != "PYTHONPATH"},
            "HOME": str(root.parent),
            "PATH": f"{root / 'fakebin'}:{os.environ['PATH']}",
            "CARGO_TARGET_DIR": str(root.parent / "target"),
            "OAL_PYTHON": sys.executable,
            "OAL_RUNS": str(runs),
            **(env or {}),
        },
        check=False,
        timeout=600,
    )


def test_run_all_refuses_a_budget_without_a_constraint_and_threads_over_the_ceiling(tmp_path):
    root = _tree(tmp_path)
    runs = tmp_path / "out"
    for args in (
        ["dev", "--budget-minutes", "60"],
        ["dev", "--constraint", "host reclaimed"],
        ["dev", "--workers", "21"],
        # Below D's configured pools while D is planned (ruling G read literally): refused
        # before the build, the freeze or any study.
        ["dev", "--workers", "19"],
        ["eval", "--workers", "6"],
    ):
        r = _run_all(root, runs, *args)
        assert r.returncode == 2, (args, r.stderr)
        assert not (runs / "program" / "freeze-dev.json").exists(), args
        assert not (runs / "program" / "freeze.json").exists(), args
    r = _run_all(root, runs, "dev", "--workers", "19")
    assert "D's configured pools sum to 20 threads, above --workers 19" in r.stderr
    assert not (tmp_path / "calls.log").exists()


def test_run_all_runs_the_registered_plan_in_order_uncapped(tmp_path):
    """The registered plan end to end with stand-in runners: A, B, F, E, C, D one after
    another, none under a timeout, D with no cap, E at its registered tier (locked), and every
    step measured."""
    root = _tree(tmp_path)
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev")  # the default cap: the registered 20
    assert r.returncode == 0, r.stderr[-3000:]
    calls = (tmp_path / "calls.log").read_text().splitlines()
    assert [c.split()[0] for c in calls] == [f"run_{x}.sh" for x in "abfecd"]
    assert next(c for c in calls if c.startswith("run_c.sh")).startswith(
        "run_c.sh dev --workers 12"
    )
    assert all("parent=timeout" not in c for c in calls), calls
    d = next(c for c in calls if c.startswith("run_d.sh"))
    assert "--cap-min" not in d and d.startswith("run_d.sh dev --workers 6")
    e = next(c for c in calls if c.startswith("run_e.sh"))
    assert "--arms all" in e
    lock = json.loads((runs / "program/e/dev/tier-lock.json").read_text())
    assert lock["tier"] == "64x12" and "lateness has no effect" in lock["reason"]
    steps = _steps(runs / "program/steps-dev.jsonl")
    by = {s["name"]: s for s in steps}
    for x in "abfecd":
        s = by[x]
        assert s["status"] == "done" and s["exit"] == 0 and s["window_end_epoch"] is None
        assert s["attempts"] and s["cpu_s"] is not None
        # A stand-in can end before the sampling loop starts: no sample, so the peak reads 0.
        assert s["peak_threads_sampled"] or s["wall_s"] < len(s["attempts"]) * ln.SAMPLE_S
    t = json.loads((runs / "program/timings-dev.json").read_text())
    assert t["schema"] == "oal.program.timings/2" and t["contingency"] is None
    assert t["per_study"]["e"]["launches"] == 1 and t["per_study"]["e"]["restarts"] == 0
    plan = json.loads((runs / "program/plan-dev.json").read_text())
    assert plan["uncapped"] and plan["workers"] == 20
    assert {x: e["thread_total"] for x, e in plan["experiments"].items()} == {
        "a": 20,
        "b": 20,
        "f": 20,
        "e": 8,
        "c": 20,
        "d": 20,
    }
    # A rerun skips what is done.
    (tmp_path / "calls.log").unlink()
    r = _run_all(root, runs, "dev", "--workers", "20")
    assert r.returncode == 0 and not (tmp_path / "calls.log").exists(), r.stderr[-2000:]


def test_a_study_blocked_under_this_freeze_is_never_launched_again(tmp_path):
    """A study whose registered check failed (exit 3) was launched
    again by every resumed run_all, a genuine result rerun. Blocked under this freeze it is
    final; under another freeze, or in development with --fresh, it runs again."""
    root = _tree(tmp_path, body={"f": "exit 3"})
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)

    def f_calls() -> int:
        log = tmp_path / "calls.log"
        lines = log.read_text().splitlines() if log.exists() else []
        return sum(1 for c in lines if c.split()[0] == "run_f.sh")

    for _ in range(3):
        r = _run_all(root, runs, "eval")
        assert r.returncode == 0, r.stderr[-3000:]
    assert f_calls() == 1
    assert "a registered check failed, and that result is final" in r.stderr
    f = [x for x in _steps(prog / "steps.jsonl") if x["name"] == "f"]
    assert [(x["status"], x["classification"]) for x in f] == [("failed", "blocked")]
    assert f[0]["freeze_fingerprint"] == FREEZE["fingerprint"]
    (start,) = [x for x in _steps(prog / "steps.jsonl", started=True) if x["name"] == "f"]
    assert start["freeze_fingerprint"] == FREEZE["fingerprint"]
    # Another freeze (a new commit): the earlier result does not bind it.
    other = {**FREEZE, "fingerprint": "fp-other"}
    fz = root / "experiments" / "program" / "freeze.sh"
    fz.write_text(fz.read_text().replace(json.dumps(FREEZE), json.dumps(other)))
    _gates_record(prog, gates, freeze_fingerprint="fp-other")
    r = _run_all(root, runs, "eval")
    assert r.returncode == 0, r.stderr[-3000:]
    assert f_calls() == 2
    # Development: final too, unless --fresh.
    r = _run_all(root, runs, "dev")
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert f_calls() == 3
    r = _run_all(root, runs, "dev", "--fresh")
    assert r.returncode == 0, r.stderr[-3000:]
    assert f_calls() == 4


def test_run_all_retries_an_infrastructure_failure_and_blocks_c_without_f(tmp_path):
    """eval: F crashes three times (two retries, identical inputs), so C, which needs F's full
    production run, is not run; D and the rest are independent and run. Gates are recorded as
    passed beforehand (they are not what this tests)."""
    root = _tree(tmp_path, body={"f": "kill -9 $$"})
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    (prog / "steps.jsonl").write_text(
        json.dumps(
            {
                "name": "gates",
                "exit": 0,
                "wall_s": 0,
                "threads": 0,
                "status": "done",
                "reason": "fixture",
            }
        )
        + "\n"
    )
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)
    r = _run_all(root, runs, "eval")
    assert r.returncode == 0, r.stderr[-3000:]
    calls = [c.split()[0] for c in (tmp_path / "calls.log").read_text().splitlines()]
    assert calls == [
        "run_a.sh",
        "run_b.sh",
        "run_f.sh",
        "run_f.sh",
        "run_f.sh",
        "run_e.sh",
        "run_d.sh",
    ]
    by = {s["name"]: s for s in _steps(prog / "steps.jsonl")}
    assert by["f"]["status"] == "failed" and by["f"]["restarts"] == 2
    assert by["c"]["status"] == "not run" and "full tier" in by["c"]["reason"]
    assert by["a"]["threads"] == 20  # eval: the registered 20 threads
    # A failed gate stops only its own study.
    (prog / "steps.jsonl").write_text(
        json.dumps(
            {
                "name": "gates",
                "exit": 0,
                "wall_s": 0,
                "threads": 0,
                "status": "done",
                "reason": "fixture",
            }
        )
        + "\n"
    )
    gates["G5"] = {"status": "failed"}
    _gates_record(prog, gates)
    (tmp_path / "calls.log").unlink()
    r = _run_all(root, runs, "eval")
    assert r.returncode == 0, r.stderr[-3000:]
    by = {s["name"]: s for s in _steps(prog / "steps.jsonl")}
    assert by["e"]["status"] == "not run" and "G5" in by["e"]["reason"]
    assert "run_d.sh" in (tmp_path / "calls.log").read_text()


@pytest.mark.parametrize(
    ("budget", "tier", "arms"),
    [(40.0, "64x6-E1", pl.E_ARMS_E1), (15.0, "64x2-nominal", pl.E_ARMS_TWO)],
)
def test_both_reduced_mission_launches_run_through_a_real_timeout(tmp_path, budget, tier, arms):
    """Rulings E and G: a documented contingency whose window fits only a reduced E tier runs
    that tier through the executable run_e.sh --arms path under coreutils `timeout` (program
    review F3: a shell function given to `timeout` exited 127 and never ran). Costs are synthetic: 30 CPU s per arm, warm
    or cold, 30 s solo arm and 30 s analysis, 1 MiB per arm."""
    root = _tree(tmp_path, runners="abe")
    runs = tmp_path / "out"
    _dev_costs(
        runs / "program",
        e1_cpu_s=30.0,
        cold_cpu_s=30.0,
        rss_mib=1.0,
        analysis_s=30.0,
        # A and B's windows give E the launch overhead's slack at twenty threads.
        a_s=WINDOW_SLACK_S,
        b_s=WINDOW_SLACK_S,
    )
    r = _run_all(
        root,
        runs,
        "dev",
        "--workers",
        "20",  # E runs at most eight
        "--budget-minutes",
        str(budget),
        "--constraint",
        "synthetic: the host is reclaimed early",
        env={pl.MEM_OVERRIDE: "64"},
    )
    assert r.returncode == 0, r.stderr[-3000:]
    cont = json.loads((runs / "program/contingency-dev.json").read_text())
    assert cont["experiments"]["e"]["tier"] == tier
    lock = json.loads((runs / "program/e/dev/tier-lock.json").read_text())
    assert lock["tier"] == tier and lock["calculation"]["workers"] == 8
    calls = (tmp_path / "calls.log").read_text().splitlines()
    e = [c for c in calls if c.startswith("run_e.sh")]
    assert e == [f"run_e.sh dev --workers 8 --arms {arms} parent=timeout"], calls
    steps = {s["name"]: s for s in _steps(runs / "program/steps-dev.jsonl")}
    assert steps["e"]["status"] == "done" and steps["e"]["tier"] == tier
    assert steps["e"]["window_end_epoch"] == pytest.approx(
        cont["experiments"]["e"]["window_end_epoch"]
    )
    # A resume follows the recorded contingency: its window end is never reset.
    r = _run_all(
        root,
        runs,
        "dev",
        "--workers",
        "20",  # E runs at most eight
        "--budget-minutes",
        "999",
        "--constraint",
        "another",
        env={pl.MEM_OVERRIDE: "64"},
    )
    assert r.returncode == 0 and "already recorded" in r.stderr, r.stderr[-2000:]
    assert json.loads((runs / "program/contingency-dev.json").read_text()) == cont


def test_d_does_not_start_training_without_a_positive_remainder(tmp_path):
    """Ruling G: in a bounded contingency D's cap is its window's remainder less three minutes;
    with no positive remainder D is not started."""
    root = _tree(tmp_path)
    runs = tmp_path / "out"
    # A and B cost next to nothing; F, E and C have no measured cost, so the contingency
    # omits them; D is sized from its cost.
    # A and B's windows give D the launch overhead's slack at twenty threads.
    _dev_costs(runs / "program", a_s=WINDOW_SLACK_S, b_s=WINDOW_SLACK_S)
    shutil.rmtree(runs / "program" / "e")
    _cost_json(runs / "program", "d", 0.0000001)
    r = _run_all(
        root, runs, "dev", "--workers", "20", "--budget-minutes", "60", "--constraint", "synthetic"
    )
    assert r.returncode == 0, r.stderr[-3000:]
    d = [c for c in (tmp_path / "calls.log").read_text().splitlines() if c.startswith("run_d")]
    assert len(d) == 1 and "--cap-min" in d[0] and "parent=timeout" in d[0]
    cap = float(d[0].split("--cap-min ")[1].split()[0])
    cont = json.loads((runs / "program/contingency-dev.json").read_text())
    window = (cont["experiments"]["d"]["window_end_epoch"] - cont["start_epoch"]) / 60
    assert 0 < cap <= window - 3 + 0.01
    # The same window, now with less than three minutes left: D is not started.
    cont["experiments"]["d"]["window_end_epoch"] = time.time() + 120
    (runs / "program/contingency-dev.json").write_text(json.dumps(cont))
    steps = runs / "program/steps-dev.jsonl"
    steps.write_text("".join(json.dumps(s) + "\n" for s in _steps(steps) if s["name"] != "d"))
    (tmp_path / "calls.log").unlink()
    r = _run_all(root, runs, "dev", "--workers", "20")  # resumes under the recorded contingency
    assert r.returncode == 0, r.stderr[-3000:]
    assert not (tmp_path / "calls.log").exists()
    d = {s["name"]: s for s in _steps(steps)}["d"]
    assert d["status"] == "not run" and "no positive remainder" in d["reason"]


def test_run_e_refuses_arms_other_than_the_locked_tier(tmp_path):
    """Ruling E: once run_all has locked E's tier, run_e.sh eval runs only that tier."""
    lock = tmp_path / "tier-lock.json"
    assert pl.e_arms_refusal(lock, pl.E_ARMS_ALL) is None  # no lock yet: the registered tier
    # No lock: a reduced tier would run with no recorded ruling E calculation.
    for reduced in (pl.E_ARMS_E1, pl.E_ARMS_TWO, "e1"):
        assert "tier lock of ruling E" in pl.e_arms_refusal(lock, reduced)
    assert pl.main(["check-e-arms", "--lock", str(lock), "--arms", pl.E_ARMS_TWO]) == 2
    lock.write_text(json.dumps({"tier": "64x6-E1", "arms": pl.E_ARMS_E1}))
    assert pl.e_arms_refusal(lock, pl.E_ARMS_E1) is None
    assert "locked tier is 64x6-E1" in pl.e_arms_refusal(lock, pl.E_ARMS_ALL)
    assert pl.main(["check-e-arms", "--lock", str(lock), "--arms", pl.E_ARMS_TWO]) == 2
    lock.write_text(json.dumps({"tier": "omit", "arms": None}))
    assert pl.e_arms_refusal(lock, pl.E_ARMS_TWO) is not None
    lock.write_text(json.dumps({"tier": "64x12", "arms": pl.E_ARMS_ALL}))
    assert pl.main(["check-e-arms", "--lock", str(lock), "--arms", "all"]) == 0


def test_the_report_shows_the_uncapped_plan_and_each_launchs_measured_record(tmp_path):
    """Ruling G: the engineering section names the uncapped plan and, per launch, the actual
    threads, CPU, peak memory, restarts and failures recorded by the launcher."""
    from oal.program import report as rp

    runs, root = tmp_path / "runs", _root_with_runners(tmp_path, "abce")
    pl.write_plan(runs, pl.make_plan(runs, "dev", 7, mem_gib=64, root=root))
    step = {
        "name": "a",
        "exit": 0,
        "wall_s": 12.0,
        "threads": 7,
        "status": "done",
        "cpu_s": 80.5,
        "peak_rss_mib_process": 321.0,
        "restarts": 1,
        "failures": [{"exit": 137, "classification": "infrastructure failure"}],
    }
    over = {
        **step,
        "name": "c",
        "tier": "32-parents",
        "tier_planned": "1024-parents",
        "threads_over_plan": "sampled peak of 24 threads exceeds the plan's 8 compute threads",
    }
    (runs / "timings-dev.json").write_text(json.dumps({"steps": [step, over]}))
    html, _ = rp.build_report(runs)
    assert "uncapped and sequential at full allocation" in html
    # One row per launch: wall, CPU, peak memory, threads, the configured sum (none recorded
    # here), the sampled peak, exit, then restarts and failures.
    row = re.search(r"<tr><td[^>]*>run_all development step a</td>(.*?)</tr>", html).group(1)
    cells = re.findall(r"<td[^>]*>(.*?)</td>", row)
    assert cells[:7] == ["12.0", "80.5", "321", "7", "not recorded", "not sampled", "0"], cells
    assert cells[-1] == "memory of one process only; 1 restart; 1 failure"
    row = re.search(r"<tr><td[^>]*>run_all development step c</td>(.*?)</tr>", html).group(1)
    note = re.findall(r"<td[^>]*>(.*?)</td>", row)[-1]
    assert note.startswith("memory of one process only; 1 restart; 1 failure; ran tier 32-parents")
    assert "planned 1024-parents; sampled peak of 24 threads" in note
    assert "cap (min)" not in html


# A stand-in for the gates module: records each call; fails G0 on its first call and passes
# every gate after; ``crash`` makes a call die before writing anything.
_GATES_STANDIN = """
import json, os, pathlib, sys
runs = pathlib.Path(sys.argv[sys.argv.index("--runs") + 1])
mode = sys.argv[sys.argv.index("--mode") + 1]
log = pathlib.Path(os.environ["GATES_LOG"])
calls = len(log.read_text().splitlines()) if log.exists() else 0
with log.open("a") as fh:
    fh.write("gates\\n")
if os.environ.get("GATES_CRASH_FIRST") and calls == 0:
    os.kill(os.getpid(), 9)
f = json.loads((runs / ("freeze.json" if mode == "eval" else "freeze-dev.json")).read_text())
first = calls == 0 and not os.environ.get("GATES_CRASH_FIRST")
gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
if first:
    gates["G0"] = {"status": "failed"}
rec = {"complete": True, "freeze_fingerprint": f["fingerprint"],
       "native_module_sha256": f["native_module_sha256"], "gates": gates}
(runs / ("gates.json" if mode == "eval" else "gates-dev.json")).write_text(json.dumps(rec))
sys.exit(3 if first else 0)
"""


def test_a_completed_gates_record_of_the_freeze_is_final_pass_or_fail(tmp_path):
    """G0 fails on the frozen build. A resumed run_all (the documented resume after any
    interruption) never reruns the gates for the same freeze, so a later pass of a flaky test
    cannot open the studies the failure blocked. Only a gates step that crashed before writing
    its verdict runs again."""
    root = _tree(tmp_path, modules={"gates.py": _GATES_STANDIN})
    runs = tmp_path / "out"
    log = tmp_path / "gates.log"
    env = {"GATES_LOG": str(log)}
    for _ in range(2):
        r = _run_all(root, runs, "eval", env=env)
        assert r.returncode == 0, r.stderr[-3000:]
    assert log.read_text().splitlines() == ["gates"]  # run once, never rerolled
    rec = json.loads((runs / "program/gates.json").read_text())
    assert rec["gates"]["G0"]["status"] == "failed"
    assert not (tmp_path / "calls.log").exists()  # G0 failed: no study runs
    by = [s for s in _steps(runs / "program/steps.jsonl") if s["name"] == "a"]
    assert by and all(s["status"] == "not run" and "G0" in s["reason"] for s in by)
    assert "complete and final" in r.stderr

    # A gates step that crashed wrote no verdict: it runs again (the launcher's retry), and
    # its verdict, once written, decides.
    root2 = _tree(tmp_path / "second", modules={"gates.py": _GATES_STANDIN})
    runs2, log2 = tmp_path / "out2", tmp_path / "gates2.log"
    r = _run_all(root2, runs2, "eval", env={"GATES_LOG": str(log2), "GATES_CRASH_FIRST": "1"})
    assert r.returncode == 0, r.stderr[-3000:]
    assert log2.read_text().splitlines() == ["gates", "gates"]
    gates = [s for s in _steps(runs2 / "program/steps.jsonl") if s["name"] == "gates"]
    assert gates[0]["restarts"] == 1 and gates[0]["status"] == "done"
    calls = (tmp_path / "second/calls.log").read_text()
    assert "run_a.sh" in calls

    # A gates record of another freeze is not this freeze's record, but the launcher's own
    # record holds this freeze's verdict (blocked): final, so the gates are not rerun under it
    # and no study runs.
    rec = json.loads((runs / "program/gates.json").read_text())
    rec["freeze_fingerprint"] = "another build"
    (runs / "program/gates.json").write_text(json.dumps(rec))
    r = _run_all(root, runs, "eval", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert log.read_text().splitlines() == ["gates"]
    assert "is never run again" in r.stderr
    assert not (tmp_path / "calls.log").exists()
    # Under another freeze (a new commit) the gates run.
    other = {**FREEZE, "fingerprint": "fp-other"}
    fz = root / "experiments" / "program" / "freeze.sh"
    fz.write_text(fz.read_text().replace(json.dumps(FREEZE), json.dumps(other)))
    r = _run_all(root, runs, "eval", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert log.read_text().splitlines() == ["gates", "gates"]


def test_a_study_counts_as_started_from_its_launch(tmp_path):
    """run_all killed hours into F's generation leaves no step row and no rows file, only the
    held-out directory F bound to the freeze. A contingency recorded on resume must not treat
    F as unstarted work (ruling G: never reclassify a started matrix)."""
    runs = tmp_path / "runs"
    for x in "ab":
        (runs / x / "eval").mkdir(parents=True)
        (runs / x / "eval" / "rows.jsonl").write_text('{"seed": 1}\n')
    steps = runs / "steps.jsonl"
    steps.write_text(
        "".join(json.dumps({"name": x, "exit": 0, "status": "done"}) + "\n" for x in "ab")
    )
    (runs / "f/eval").mkdir(parents=True)
    (runs / "f/eval/freeze-binding.json").write_text("{}")
    assert pl.started(runs, "eval") == ["a", "b", "f"]
    # The launcher marks the launch started before its first attempt: development too, and
    # before the runner has created anything.
    dev = tmp_path / "dev"
    dev.mkdir()
    marker = dev / "started"
    cmd = ["sh", "-c", f'test -s "{dev}/steps-dev.jsonl" && touch "{marker}"']
    ln.launch(cmd, steps=dev / "steps-dev.jsonl", name="f", threads=2, tier="full")
    assert marker.exists()  # the started line was there while the command ran
    assert pl.started(dev, "dev") == ["f"]
    (dev / "steps-dev.jsonl").write_text(
        json.dumps({"name": "e", "exit": None, "status": "started"}) + "\n"
    )
    assert pl.started(dev, "dev") == ["e"]  # a launch killed before it finished


def test_fs_cost_reaches_the_plan_in_the_plans_unit(tmp_path):
    """F's cost goes through FStudy.cost on an oal.f.freeze/3 record (not cost.json): the
    build and audit wall times times the workers over the smoke tier's 208 planned decisions,
    plus the dry run as a fixed serial part. The full tier at 20 threads is then projected from
    the same rate, not from the whole smoke build's wall time per decision (which projected
    15 minutes for a build that scales to under one)."""
    from oal.program import f_audit

    runs, root = tmp_path / "runs", _root_with_runners(tmp_path)
    d = runs / "f" / "dev"
    d.mkdir(parents=True)
    smoke = {"train": 128, "dev": 32, "test": 32, "holdout": 16}
    freeze = {
        "schema": f_audit.FREEZE_SCHEMA,
        "status": "development",
        "profile": "development",
        "tier": "smoke",
        "tier_quotas": smoke,
        "quotas_met": {"all": True, "cells": {}},
        "cost_measured": {"corpus_wall_s": 2.6959, "audit_wall_s": 1.3},
    }
    d.joinpath("freeze.json").write_text(json.dumps(freeze))
    d.joinpath("run.json").write_text(
        json.dumps({"tier": "smoke", "tier_quotas": smoke, "jobs": 6})
    )
    d.joinpath("wall.json").write_text(json.dumps({"corpus_s": 3, "audit_s": 2, "dryrun_s": 30}))
    c = pl.measured_cost(runs, "f")
    rate = (2.6959 + 1.3) * 6 / 208
    assert c["cpu_s_per_unit"] == pytest.approx(rate) and c["fixed_serial_s"] == 30.0
    assert "planned corpus decision" in c["unit"]
    plan = pl.make_plan(runs, "dev", 20, mem_gib=64, root=root)
    want = (5632 * rate / 20 + 30.0) * pl.HEADROOM / 60
    assert plan["experiments"]["f"]["projected_minutes"] == pytest.approx(want, abs=0.01)
    assert plan["experiments"]["f"]["projected_minutes"] < 2.0
    # An unmet quota or an unmeasured part gives no cost: never a guess.
    d.joinpath("freeze.json").write_text(json.dumps({**freeze, "quotas_met": {"all": False}}))
    assert pl.measured_cost(runs, "f") is None
    d.joinpath("freeze.json").write_text(json.dumps(freeze))
    d.joinpath("wall.json").unlink()
    assert pl.measured_cost(runs, "f") is None


def test_the_launcher_records_the_tier_the_runner_ran_and_flags_threads_over_the_plan(tmp_path):
    """A step row keeps the plan's tier as ``tier_planned`` and, when the runner states what it
    ran (F's freeze.json, C's manifest.json, D's plan.json), records that as the tier; a sampled
    thread peak above the plan's count is flagged in the row."""
    steps = tmp_path / "steps.jsonl"
    rec = tmp_path / "run.json"
    cmd = ["sh", "-c", f"""echo '{{"tier": "smoke", "profile": "dev"}}' > "{rec}" """]
    row = ln.launch(cmd, steps=steps, name="f", threads=2, tier="full", tier_report=rec)
    assert row["tier"] == "smoke (dev)" and row["tier_planned"] == "full"
    assert row["tier_source"] == f"runner ({rec})"
    # A record left by an earlier launch is not this launch's.
    os.utime(rec, (time.time() - 3600, time.time() - 3600))
    row = ln.launch(["true"], steps=steps, name="f", threads=2, tier="full", tier_report=rec)
    assert row["tier"] == "full" and row["tier_source"] == "plan"
    man = tmp_path / "manifest.json"
    cmd = ["sh", "-c", f"""echo '{{"evaluation": {{"parents": 64}}}}' > "{man}" """]
    row = ln.launch(cmd, steps=steps, name="c", threads=2, tier="1024-parents", tier_report=man)
    assert row["tier"] == "64-parents" and row["tier_planned"] == "1024-parents"
    # Threads: a tree of four sleeping shells against a plan of one.
    busy = ["sh", "-c", "sleep 3 & sleep 3 & sleep 3 & wait"]
    row = ln.launch(busy, steps=steps, name="a", threads=1, tier="full", thread_total=1)
    assert row["thread_total"] == 1 and row["peak_threads_sampled"] > 1
    assert "exceeds the plan's 1 configured threads" in row["threads_over_plan"]
    row = ln.launch(["true"], steps=steps, name="a", threads=1, tier="full", thread_total=64)
    assert "threads_over_plan" not in row


def test_only_a_b_and_e_carry_the_parent_count_in_their_step_name(tmp_path):
    """--parents applies to A, B and E only: F, C and D ignore it, so their steps are neither
    named for it nor rerun when it changes; F's and C's steps carry the tier their runners
    report, D's development step is the calibration."""
    f_rec = 'mkdir -p "$OAL_RUNS/program/f/dev"; echo \'{"tier": "smoke"}\' > "$OAL_RUNS/program/f/dev/freeze.json"'
    c_rec = (
        'mkdir -p "$OAL_RUNS/program/c/dev"; '
        'echo \'{"evaluation": {"parents": 32}}\' > "$OAL_RUNS/program/c/dev/manifest.json"'
    )
    root = _tree(tmp_path, body={"f": f_rec, "c": c_rec})
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev", "--workers", "20", "--parents", "2")
    assert r.returncode == 0, r.stderr[-3000:]
    by = {s["name"]: s for s in _steps(runs / "program/steps-dev.jsonl")}
    assert set(by) == {"a@2-parents", "b@2-parents", "e@2-parents", "f", "c", "d"}
    assert by["f"]["tier"] == "smoke" and by["f"]["tier_planned"] == "full"
    assert by["c"]["tier"] == "32-parents" and by["c"]["tier_planned"] == "1024-parents"
    assert by["d"]["tier"] == "calibration (development)"
    assert by["c"]["thread_total"] == 20 and by["c"]["threads"] == 12
    assert by["f"]["thread_total"] == 20 and by["d"]["thread_total"] == 20
    # Another parent count reruns A, B and E only.
    (tmp_path / "calls.log").unlink()
    r = _run_all(root, runs, "dev", "--workers", "20", "--parents", "3")
    assert r.returncode == 0, r.stderr[-3000:]
    calls = (tmp_path / "calls.log").read_text().splitlines()
    assert [c.split()[0] for c in calls] == [f"run_{x}.sh" for x in "abe"]


def test_prepare_writes_the_freeze_gates_and_plan_and_starts_no_study(tmp_path):
    """The operator sequence: run_all.sh eval --prepare stops before any study, so the freeze
    checklist can read the freeze, the gates and the plan; the same command without --prepare
    then runs the studies against that freeze, never rerunning the final gates record."""
    root = _tree(tmp_path, modules={"gates.py": _GATES_STANDIN})
    runs = tmp_path / "out"
    log = tmp_path / "gates.log"
    env = {"GATES_LOG": str(log), "GATES_CRASH_FIRST": "1"}  # then every gate passes
    r = _run_all(root, runs, "eval", "--prepare", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "no study started" in r.stderr
    prog = runs / "program"
    assert (prog / "freeze.json").exists() and (prog / "gates.json").exists()
    plan = json.loads((prog / "plan.json").read_text())
    assert plan["freeze_fingerprint"] == FREEZE["fingerprint"]
    assert not (tmp_path / "calls.log").exists()
    assert {s["name"] for s in _steps(prog / "steps.jsonl")} == {"gates"}
    assert pl.started(prog, "eval") == []
    r = _run_all(root, runs, "eval", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert log.read_text().splitlines() == ["gates", "gates"]  # the crash and one verdict
    calls = (tmp_path / "calls.log").read_text().splitlines()
    assert [c.split()[0] for c in calls] == [f"run_{x}.sh" for x in "abfecd"]
    # A contingency is the run's, never a preparation's.
    r = _run_all(root, runs, "eval", "--prepare", "--budget-minutes", "9", "--constraint", "x")
    assert r.returncode == 2


# ----------------------------------------------------------------------------- crashed launches


def _all_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_a_launch_records_its_launcher_and_keeps_a_heartbeat_until_its_end(tmp_path):
    steps = tmp_path / "steps.jsonl"
    seen = tmp_path / "seen"
    # The command copies the heartbeat directory while it runs: the launch's own heartbeat.
    cmd = ["sh", "-c", f"sleep 0.3; cp -r {tmp_path / 'launches'} {seen}"]
    row = ln.launch(cmd, steps=steps, name="e", threads=1, tier="full", thread_total=1)
    start, end = _all_rows(steps)
    assert start["status"] == "started" and start["pid"] == os.getpid()
    assert start["launch_id"] == end["launch_id"] == row["launch_id"] and end["pid"] == os.getpid()
    beat = json.loads((seen / f"{start['launch_id']}.json").read_text())
    assert beat["name"] == "e" and beat["alive_epoch"] >= start["started_epoch"]
    # Gone once the end is written; nothing to reconcile.
    assert not (tmp_path / "launches" / f"{start['launch_id']}.json").exists()
    assert ln.reconcile(steps) == [] and len(_all_rows(steps)) == 2


def test_an_unmatched_start_becomes_a_crashed_attempt_that_counts_as_a_restart(tmp_path):
    """A whole run killed during a launch leaves a start and no end.
    The next run_all records it as a crashed attempt: wall time from its start to the last
    heartbeat, CPU time unknown (a sampled lower bound kept apart), one restart; the report
    lists it with that cost."""
    from oal.program import report as rp

    steps = tmp_path / "steps.jsonl"
    dead = subprocess.Popen(["true"])
    dead.wait()  # a pid that is no launcher now
    t0 = 1_800_000_000.0
    start = {
        "name": "e",
        "exit": None,
        "status": "started",
        "tier": "64x12",
        "threads": 8,
        "thread_total": 8,
        "pid": dead.pid,
        "launch_id": "abc",
        "started_epoch": t0,
        "started_utc": "2027-01-15T08:00:00Z",
    }
    done = {"exit": 1, "classification": "infrastructure failure", "wall_s": 10.0, "cpu_s": 7.5}
    steps.write_text(json.dumps(start) + "\n")
    beat = {
        "name": "e",
        "launch_id": "abc",
        "alive_epoch": t0 + 135.0,
        "alive_utc": "2027-01-15T08:02:15Z",
        "attempts_done": [done],
        "running": {"attempt_started_epoch": t0 + 10.0, "cpu_s_sampled_lower_bound": 400.0},
    }
    ln._write_atomic(ln.heartbeat_path(steps, "abc"), beat)
    # A start whose launcher still runs is not closed.
    live = {**start, "launch_id": "live", "pid": os.getpid(), "name": "c"}
    with steps.open("a") as fh:
        fh.write(json.dumps(live) + "\n")
    with mock.patch.object(ln, "_launcher_running", lambda pid: pid == os.getpid()):
        (crash,) = ln.reconcile(steps)
    assert crash["status"] == "crashed" and crash["launch_id"] == "abc"
    assert crash["attempts"][0] == done
    assert crash["attempts"][1]["wall_s"] == 125.0 and crash["attempts"][1]["cpu_s"] is None
    assert crash["wall_s"] == 135.0 and crash["cpu_s"] is None
    assert crash["cpu_s_recorded_attempts"] == 7.5 and crash["cpu_s_sampled_lower_bound"] == 400.0
    assert crash["restarts"] == 2 and crash["failures"] == ["infrastructure failure", "crashed"]
    assert not ln.heartbeat_path(steps, "abc").exists()
    # Reconciling again records nothing more; the live launch stays open.
    with mock.patch.object(ln, "_launcher_running", lambda pid: pid == os.getpid()):
        assert ln.reconcile(steps) == []
    # Without a heartbeat the wall time is unknown, never guessed.
    steps2 = tmp_path / "two" / "steps.jsonl"
    steps2.parent.mkdir()
    steps2.write_text(json.dumps({**start, "launch_id": "nobeat"}) + "\n")
    (crash2,) = ln.reconcile(steps2)
    assert crash2["wall_s"] is None and crash2["wall_source"] == "none recorded"
    # The report lists the crashed launch with what was measured.
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "steps.jsonl").write_text(steps.read_text())
    gone = rp.interrupted_launches(rp.read_rows(runs / "steps.jsonl"))
    assert [(r["name"], r["interruption"]) for r in gone] == [
        ("e", "crashed"),
        ("c", "no end recorded"),
    ]
    html, _ = rp.build_report(runs)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    # The opening names what was interrupted, in a sentence, and points to the details.
    assert re.search(
        r"Run integrity: Two held-out launches \(E and C\) were interrupted[^.]*; details under "
        r"Engineering measurements",
        text,
    ), text[text.index("Run integrity") :][:300]
    assert "held-out step e , started 2027-01-15T08:00:00Z, pid" in text
    assert "measured before it ended: 135.0 s wall; CPU time unknown (at least 400.0 s" in text


def test_a_line_cut_short_by_a_crash_is_removed_before_the_next_append(tmp_path):
    """A kill during a write leaves the steps file's last line cut short. reconcile and the
    next launch remove it before appending, so the crashed row is a line of its own, every
    line parses, a second reconcile records nothing more and the report reads the file. The
    cut fragment is kept for audit (entry 144): before it is cut off it is
    appended, with the time and its byte offset, to steps.jsonl.torn, a side record that is
    never cut, and it is kept once, also after a kill between keeping and cutting it."""
    from oal.program import report as rp

    steps = tmp_path / "steps.jsonl"
    torn = tmp_path / "steps.jsonl.torn"
    dead = subprocess.Popen(["true"])
    dead.wait()  # a pid that is no launcher now
    start = {"name": "a", "exit": None, "status": "started", "launch_id": "L1", "pid": dead.pid}
    end = {"name": "a", "exit": 0, "status": "done", "launch_id": "L1", "wall_s": 5.0}
    steps.write_text(json.dumps(start) + "\n" + json.dumps(end)[:40])
    (crash,) = ln.reconcile(steps)
    assert [r["status"] for r in _all_rows(steps)] == ["started", "crashed"]
    assert crash["launch_id"] == "L1" and ln.reconcile(steps) == []
    assert [r["status"] for r in rp.read_rows(steps)] == ["started", "crashed"]
    (kept,) = _all_rows(torn)
    assert kept["fragment"] == json.dumps(end)[:40] and kept["file"] == "steps.jsonl"
    assert kept["offset"] == len(json.dumps(start)) + 1 and kept["bytes"] == 40
    assert kept["cut_utc"].endswith("Z")
    # The next launch's start line, after another cut line, is a line of its own too.
    size = steps.stat().st_size
    with steps.open("a") as fh:
        fh.write(json.dumps(start)[:30])
    # Kept, then killed before the cut: the next append keeps it no second time.
    ln.keep_torn(steps, size, json.dumps(start)[:30].encode())
    row = ln.launch(["true"], steps=steps, name="b", threads=1, tier="full")
    assert [r["status"] for r in _all_rows(steps)] == ["started", "crashed", "started", "done"]
    assert _all_rows(steps)[-1]["launch_id"] == row["launch_id"]
    assert [(k["offset"], k["fragment"]) for k in _all_rows(torn)] == [
        (kept["offset"], kept["fragment"]),
        (size, json.dumps(start)[:30]),
    ]
    assert ln.reconcile(steps) == [] and len(_all_rows(torn)) == 2


def test_a_bad_steps_line_before_the_last_is_refused_not_skipped(tmp_path):
    """Only the last line of the steps file is cut short by a kill (every append removes a cut
    line first). A bad line before it is no crash: reconcile and the blocked check refuse it
    instead of reading past it, as the report does, so no end row is silently lost."""
    from oal.program import report as rp

    steps = tmp_path / "steps.jsonl"
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"fingerprint": "fp"}))
    end = {"name": "f", "exit": 3, "status": "failed", "classification": "blocked"}
    steps.write_text(json.dumps({**end, "freeze_fingerprint": "fp"})[:40] + "\n" + "{}\n")
    for read in (ln.reconcile, lambda s: ln.blocked_final(s, "f", freeze), rp.read_rows):
        with pytest.raises(ValueError, match=r"[ :]1:? (is )?not JSON"):
            read(steps)


def test_run_all_records_a_launch_killed_with_its_run_and_counts_the_restart(tmp_path):
    """The launcher of E dies with no end line (as when the whole run is killed); the next
    run_all records the crashed attempt before launching anything, reruns E, and the timings
    count two attempts and the restart."""
    marker = tmp_path / "killed-once"
    # E's stand-in kills its own launcher (its parent, by exact pid) the first time only.
    body = {"e": f'[ -e "{marker}" ] || {{ touch "{marker}"; kill -9 $PPID; sleep 1; }}'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    rows = _all_rows(runs / "program/steps-dev.jsonl")
    assert [x["status"] for x in rows if x["name"].startswith("e")] == ["started"]
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "recorded as a crashed attempt" in r.stderr
    rows = _all_rows(runs / "program/steps-dev.jsonl")
    e = [x for x in rows if x["name"].startswith("e")]
    assert [x["status"] for x in e] == ["started", "crashed", "started", "done"]
    assert e[0]["launch_id"] == e[1]["launch_id"] != e[2]["launch_id"] == e[3]["launch_id"]
    t = json.loads((runs / "program/timings-dev.json").read_text())["per_study"]["e"]
    assert t["attempts"] == 2 and t["restarts"] == 1 and t["crashed_launches"] == 1
    assert t["restarts_across_launches"] == 1 and t["cpu_s_complete"] is False
    report = (runs / "program/report.html").read_text()
    assert "crashed: the launch ended with no end record" in report


def test_run_all_after_a_line_cut_short_by_a_crash_records_timings_and_the_report(tmp_path):
    """E's end line cut short by the kill: the next run_all records the crash on a line of its
    own, reruns E and the studies after it, and writes the timings and the report. A last line
    cut short that nothing follows (a run killed while it wrote a start) is skipped by the
    timings, as the report skips it."""
    root = _tree(tmp_path)
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    steps = runs / "program/steps-dev.jsonl"
    lines = steps.read_text().splitlines()
    e_end = max(i for i, x in enumerate(lines) if json.loads(x)["name"].startswith("e"))
    steps.write_text("\n".join(lines[:e_end]) + "\n" + lines[e_end][:40])
    # The launcher removes its heartbeat only after the end line: the kill leaves it.
    start = json.loads(lines[e_end - 1])
    # The kill came after the attempt (in its end line): the heartbeat still shows it running.
    running = {"attempt_started_epoch": start["started_epoch"] + 0.1}
    beat = {"name": "e", "launch_id": start["launch_id"], "attempts_done": [], "running": running}
    beat |= {"alive_epoch": start["started_epoch"] + 1.0, "alive_utc": start["started_utc"]}
    ln._write_atomic(ln.heartbeat_path(steps, start["launch_id"]), beat)
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "recorded as a crashed attempt" in r.stderr
    e = [x for x in _all_rows(steps) if x["name"].startswith("e")]
    assert [x["status"] for x in e] == ["started", "crashed", "started", "done"]
    t = json.loads((runs / "program/timings-dev.json").read_text())["per_study"]
    assert t["e"]["crashed_launches"] == 1 and t["d"]["launches"] == 1
    with steps.open("a") as fh:
        fh.write('{"name": "d", "exit": null, "sta')
    (runs / "program/timings-dev.json").unlink()
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((runs / "program/timings-dev.json").read_text())["per_study"] == t


_CUT_END_ROW = '''

_real_append_rows = append_rows


def append_rows(path, rows, **dumps):
    """The launcher of E is killed while it writes its end row, the first time only."""
    r = rows[0]
    marker = Path(path).parent / "cut-once"
    if str(r.get("name")).startswith("e") and "attempts" in r and not marker.exists():
        marker.write_text("")
        line = json.dumps(r, **dumps)
        with open(path, "ab") as fh:
            fh.write(line[: line.index('"reason"')].encode())
        os._exit(137)
    return _real_append_rows(path, rows, **dumps)
'''


def test_run_all_goes_on_when_a_launcher_dies_while_writing_its_end_row(tmp_path):
    """E's launcher is killed partway through its end row, after the status: run_all does
    not take that cut line for E's result (or stop on it), goes on to C and D and writes the
    timings and the report; the next run_all records E's launch as crashed and reruns it."""
    launch_py = (REPO / "python/oal/program/launch.py").read_text() + _CUT_END_ROW
    root = _tree(tmp_path, modules={"launch.py": launch_py})
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    steps = runs / "program/steps-dev.jsonl"
    rows = _all_rows(steps)
    assert [x["status"] for x in rows if x["name"].startswith("e")] == ["started"]
    assert [x["status"] for x in rows if x["name"] in ("c", "d")] == ["started", "done"] * 2
    assert (runs / "program/timings-dev.json").exists()
    assert "started, and no end was ever recorded" in (runs / "program/report.html").read_text()
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "recorded as a crashed attempt" in r.stderr
    e = [x for x in _all_rows(steps) if x["name"].startswith("e")]
    assert [x["status"] for x in e] == ["started", "crashed", "started", "done"]


def test_done_before_takes_no_end_row_cut_by_a_kill_for_a_result(tmp_path):
    """run_all's final_of (what was done_before) reads the steps file through the launcher's
    reader. An end row cut short after its status (its launcher was killed while writing it)
    is no result: the study is not done. A done row counts only for the freeze it ran under
    (rehearsal: after a new commit every development study was skipped as done), and only
    done or blocked are final: a refused, failed or interrupted launch runs again."""
    text = (PROGRAM / "run_all.sh").read_text()
    body = re.search(r"^final_of\(\) \{.*?^\}", text, re.MULTILINE | re.DOTALL).group(0)
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    base = {"name": "f", "exit": 0, "wall_s": 1.0, "threads": 1, "status": "done"}
    base |= {"reason": "tier full", "schema": "x", "classification": "done"}
    row = json.dumps(base | {"freeze_fingerprint": "fp-work"})

    def final(content: str) -> str:
        steps.write_text(content)
        script = (
            f"set -euo pipefail; FRESH=0; STEPS={steps}; FREEZE_RECORD={freeze}\n"
            f'program_py() {{ (cd "{REPO / "python"}" && "{sys.executable}" "$@"); }}\n'
            f"{body}\nfinal_of f"
        )
        r = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
        return r.stdout.strip()

    assert final(row + "\n") == "done"
    assert final(row[: row.index('"reason"')]) == ""
    assert final(row + "\n" + row[:30]) == "done"
    assert final("") == ""
    # Another freeze's row (an earlier commit) is not this freeze's result.
    assert final(json.dumps(base | {"freeze_fingerprint": "fp-old"}) + "\n") == ""
    blocked = base | {"exit": 3, "status": "failed", "classification": "blocked"}
    assert final(json.dumps(blocked | {"freeze_fingerprint": "fp-work"}) + "\n") == "blocked"
    for cls, status, code in (
        ("refused", "failed", 2),
        ("infrastructure failure", "failed", 1),
        ("interrupted", "interrupted", 130),
    ):
        end = base | {"exit": code, "status": status, "classification": cls}
        assert final(row + "\n" + json.dumps(end | {"freeze_fingerprint": "fp-work"}) + "\n") == ""


def _frozen(tmp_path: Path, fingerprint: str = "fp-work") -> Path:
    path = tmp_path / f"freeze-{fingerprint}.json"
    path.write_text(json.dumps({"fingerprint": fingerprint}))
    return path


def _counting_script(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """A command that counts its calls in ``count`` and then runs ``body`` with ``$n`` the
    call's number (1 for the first)."""
    count = tmp_path / "count"
    script = tmp_path / "work.sh"
    script.write_text(f'#!/bin/sh\necho x >> "{count}"\nn=$(wc -l < "{count}")\n{body}\n')
    script.chmod(0o755)
    return script, count


def _launcher(steps: Path, freeze: Path, *cmd: str, **kw) -> subprocess.Popen:
    """The launcher in a process of its own (so a command can kill it, as a whole-run kill
    does), from python/ so `oal` imports."""
    return subprocess.Popen(
        [sys.executable, "-m", "oal.program.launch", "--steps", str(steps), "--name", "f",
         "--threads", "1", "--tier", "full", "--freeze", str(freeze), "--", *cmd],
        cwd=REPO / "python", stderr=subprocess.PIPE, text=True, **kw,
    )  # fmt: skip


def _calls(count: Path) -> int:
    return len(count.read_text().splitlines()) if count.exists() else 0


def test_retries_are_counted_over_every_launch_of_the_same_frozen_work(tmp_path, capsys):
    """Ruling G: at most two infrastructure retries of the same frozen work over all launches.
    Two failures, then a whole-run kill inside the third attempt (its launcher dies with no end
    line), then no fourth attempt: the next launch reconciles the crash, counts three attempts
    and refuses before it runs anything, saying what is recorded and that the work stays
    incomplete. A crash inside the first attempt leaves at most two."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    script, count = _counting_script(
        tmp_path, '[ "$n" -le 2 ] && exit 1\nkill -9 $PPID\nsleep 1\nexit 0'
    )
    p = _launcher(steps, freeze, str(script))
    p.communicate(timeout=120)
    assert p.returncode == -9 and _calls(count) == 3
    assert [r["status"] for r in _all_rows(steps)] == ["started"]
    kw = {"steps": steps, "name": "f", "threads": 1, "tier": "full", "freeze": freeze}
    with pytest.raises(ln.LaunchRefused, match="no further attempt starts") as e:
        ln.launch([str(script)], **kw)
    assert "3 attempts under freeze fp-work at tier full are recorded over 1 launches" in str(
        e.value
    )
    assert "2 infrastructure failure, 1 crashed" in str(e.value)
    assert "f stays incomplete under this freeze" in str(e.value)
    assert _calls(count) == 3  # the fourth attempt never started
    # The refusal appends one line that ran nothing, so the report can say why f is incomplete.
    _, refused = _all_rows(steps)
    assert (refused["status"], refused["exit"], refused["attempts"]) == ("not run", 2, [])
    assert refused["classification"] == "refused" and "stays incomplete" in refused["reason"]
    assert refused["freeze_fingerprint"] == "fp-work" and refused["retries_spent"] == 3
    # Reconciled (as run_all does before any launch): the same count, the same refusal.
    assert len(ln.reconcile(steps)) == 1
    with pytest.raises(ln.LaunchRefused, match="no further attempt starts"):
        ln.launch([str(script)], **kw)
    crash = _all_rows(steps)[2]
    assert crash["status"] == "crashed" and crash["freeze_fingerprint"] == "fp-work"
    assert [a["classification"] for a in crash["attempts"]] == [
        "infrastructure failure",
        "infrastructure failure",
        "crashed",
    ]
    # From the command line: exit 2, the same message, still nothing run or appended.
    args = ["--steps", str(steps), "--name", "f", "--threads", "1", "--tier", "full"]
    assert ln.main([*args, "--freeze", str(freeze), "--", str(script)]) == 2
    assert "stays incomplete" in capsys.readouterr().err
    assert _calls(count) == 3 and len(_all_rows(steps)) == 5
    assert [r["status"] for r in _all_rows(steps)][3:] == ["not run", "not run"]
    # Other frozen work has its own count: another freeze, or another tier.
    other = _frozen(tmp_path, "fp-other")
    sub = tmp_path / "x"
    sub.mkdir()
    script2, _ = _counting_script(sub, "exit 1")
    row = ln.launch([str(script2)], **{**kw, "freeze": other})
    assert len(row["attempts"]) == 3 and row["retries_spent"] == 3
    row = ln.launch([str(script2)], **{**kw, "tier": "half"})
    assert len(row["attempts"]) == 3
    # Development --fresh starts the count again, and its start says so.
    row = ln.launch([str(script2)], **kw, fresh=True)
    assert len(row["attempts"]) == 3
    assert [r.get("fresh") for r in _all_rows(steps) if r["status"] == "started"][-1] is True
    with pytest.raises(ln.LaunchRefused):
        ln.launch([str(script2)], **kw)

    # A crash inside the first attempt leaves at most two.
    steps = tmp_path / "one" / "steps.jsonl"
    steps.parent.mkdir()
    script, count = _counting_script(
        tmp_path / "one", '[ "$n" -eq 1 ] && { kill -9 $PPID; sleep 1; }\nexit 1'
    )
    p = _launcher(steps, freeze, str(script))
    p.communicate(timeout=120)
    assert p.returncode == -9 and _calls(count) == 1
    row = ln.launch([str(script)], **{**kw, "steps": steps})
    assert [a["classification"] for a in row["attempts"]] == ["infrastructure failure"] * 2
    assert row["retries_spent"] == 3 and _calls(count) == 3
    with pytest.raises(ln.LaunchRefused, match="3 attempts"):
        ln.launch([str(script)], **{**kw, "steps": steps})
    assert _calls(count) == 3


def test_an_operator_interruption_is_recorded_apart_and_consumes_no_retry(tmp_path):
    """SIGTERM sent to the launcher alone (its exact pid): the launcher passes it on to the
    command's process tree, records the attempt as interrupted with the operator's signal and
    writes its end line before it exits. That interruption spends no retry: the next launch of
    the same frozen work still has its three attempts."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    marker = tmp_path / "running"
    script, _ = _counting_script(
        tmp_path, f'[ "$n" -eq 1 ] && {{ touch "{marker}"; sleep 60; }}\nexit 1'
    )
    p = _launcher(steps, freeze, str(script))
    t0 = time.time()
    while not marker.exists():
        assert time.time() - t0 < 60 and p.poll() is None
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=120)
    # It ends by that same signal, after its end line, so a shell running it stops too.
    assert p.returncode == -signal.SIGTERM
    _, end = _all_rows(steps)
    assert end["status"] == "interrupted" and end["classification"] == "interrupted"
    (a,) = end["attempts"]
    assert a["operator_signal"] == "SIGTERM" and a["exit"] == -signal.SIGTERM
    assert end["retries_spent"] == 0
    kw = {"steps": steps, "name": "f", "threads": 1, "tier": "full", "freeze": freeze}
    row = ln.launch([str(script)], **kw)
    assert len(row["attempts"]) == 3 and row["retries_spent"] == 3
    # An exit 130 the launcher received no signal for is not the operator's: it counts.
    steps2 = tmp_path / "two" / "steps.jsonl"
    row = ln.launch(["sh", "-c", "exit 130"], **{**kw, "steps": steps2})
    assert row["classification"] == "interrupted" and "operator_signal" not in row["attempts"][0]
    assert row["retries_spent"] == 1


@pytest.mark.parametrize("code", [0, 3])
def test_a_final_verdict_of_frozen_work_is_never_run_again(tmp_path, code):
    steps = tmp_path / "steps.jsonl"
    kw = {"steps": steps, "name": "c", "threads": 1, "tier": "t", "freeze": _frozen(tmp_path)}
    script, count = _counting_script(tmp_path, f"exit {code}")
    ln.launch([str(script)], **kw)
    with pytest.raises(ln.LaunchRefused, match="is never run again"):
        ln.launch([str(script)], **kw)
    assert _calls(count) == 1 and len(_all_rows(steps)) == 2


def test_a_refusal_is_not_final_spends_no_attempt_and_stays_in_the_record(tmp_path):
    """Decision 1 of the round-4 merge: a refusal (exit 2) did nothing. It is never retried
    inside a launch and spends no attempt; it stays in the record; a later launch of the same
    frozen work runs (once the operator has removed the cause), with all three attempts left."""
    steps = tmp_path / "steps.jsonl"
    kw = {"steps": steps, "name": "c", "threads": 1, "tier": "t", "freeze": _frozen(tmp_path)}
    script, count = _counting_script(tmp_path, '[ "$n" -le 2 ] && exit 2\nexit 1')
    for n in (1, 2):
        row = ln.launch([str(script)], **kw)
        assert row["classification"] == "refused" and len(row["attempts"]) == 1
        assert row["retries_spent"] == 0 and _calls(count) == n
    row = ln.launch([str(script)], **kw)
    assert [a["classification"] for a in row["attempts"]] == ["infrastructure failure"] * 3
    assert _calls(count) == 5
    ends = [r for r in _all_rows(steps) if r["status"] != "started"]
    assert [r["classification"] for r in ends] == ["refused", "refused", "infrastructure failure"]


def test_run_all_never_starts_a_fourth_attempt_after_a_killed_third(tmp_path):
    """Through run_all: F fails twice, then the whole run is killed inside F's third attempt.
    The resumed run_all records the crash and launches no fourth attempt: F stays incomplete
    under this freeze, and C, which needs F's corpus, is not run."""
    count = tmp_path / "f-count"
    body = {
        "f": f'echo x >> "{count}"; n=$(wc -l < "{count}")\n'
        '[ "$n" -le 2 ] && exit 1\nkill -9 $PPID; sleep 1'
    }
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)
    for _ in range(2):
        r = _run_all(root, runs, "eval")
        assert r.returncode == 0, r.stderr[-3000:]
    assert _calls(count) == 3
    assert "no further attempt starts, and f stays incomplete under this freeze" in r.stderr
    f = [x for x in _all_rows(prog / "steps.jsonl") if x["name"] == "f"]
    assert [x["status"] for x in f] == ["started", "crashed", "not run"]
    assert len(f[1]["attempts"]) == 3
    # The refusal is recorded (exit 2, no attempt), so the report can say why F is incomplete.
    assert f[2]["classification"] == "refused" and f[2]["attempts"] == []
    assert "stays incomplete" in f[2]["reason"]
    by = {s["name"]: s for s in _steps(prog / "steps.jsonl")}
    assert by["c"]["status"] == "not run"


def _admission_python(tmp_path: Path) -> Path:
    """An interpreter that answers F's C admission (`f_corpus c-admission DIR`) with the exit
    in $ADMISSION_EXIT, logging the call, writing DIR/c_admission.json (its `c_admitted` true
    on exit 0) and printing it on stderr as the real command does, unless $ADMISSION_RECORD is
    `none`; it runs everything else with this interpreter. The admission's own checks are
    tested on a real corpus in test_f_corpus.py."""
    log = tmp_path / "admission.log"
    py = tmp_path / "python-admission"
    py.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2 $3" = "-m oal.program.f_corpus c-admission" ]; then\n'
        f'    echo "$4" >> "{log}"\n'
        '    if [ "${ADMISSION_RECORD:-}" != none ]; then\n'
        '        ok=false; [ "$ADMISSION_EXIT" = 0 ] && ok=true\n'
        '        mkdir -p "$4"\n'
        '        doc="{\\"schema\\": \\"oal.f.c_admission/1\\", \\"c_admitted\\": $ok}"\n'
        '        printf \'%s\\n\' "$doc" > "$4/c_admission.json"; printf \'%s\\n\' "$doc" >&2\n'
        "    fi\n"
        '    exit "$ADMISSION_EXIT"\n'
        "fi\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    py.chmod(0o755)
    return py


@pytest.mark.parametrize(
    ("admission", "record", "c_runs"), [(0, "", True), (3, "", False), (0, "none", False)]
)
def test_cs_dependency_on_f_reads_the_corpus_not_fs_exit(tmp_path, admission, record, c_runs):
    """F ends blocked (exit 3). When only a check of the language-model rental failed (the
    exact-resume dry run) the full production corpus still admits C, so C runs while F stays
    blocked, recorded as failed. When the corpus does not admit C (a bad corpus, a defect in an
    export C reads, a missing audit) C is not run. The admission is read from F's record
    (f/eval/c_admission.json), recorded with its hash on the c-admission line: an exit 0 that
    wrote no record admits nothing. F done admits C without asking."""
    root = _tree(tmp_path, body={"f": "exit 3"})
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)
    py = _admission_python(tmp_path)
    env = {"OAL_PYTHON": str(py), "ADMISSION_EXIT": str(admission), "ADMISSION_RECORD": record}
    r = _run_all(root, runs, "eval", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    by = {s["name"]: s for s in _steps(prog / "steps.jsonl")}
    assert by["f"]["status"] == "failed" and by["f"]["classification"] == "blocked"
    assert (tmp_path / "admission.log").read_text().splitlines() == [str(prog / "f/eval")]
    calls = [c.split()[0] for c in (tmp_path / "calls.log").read_text().splitlines()]
    assert ("run_c.sh" in calls) is c_runs
    adm = by["c-admission"]
    assert adm["status"] == ("admitted" if c_runs else "not admitted")
    assert adm["exit"] == (0 if c_runs else 3)
    if record == "none":
        assert adm["admission"] is None and "no c_admission.json" in adm["admission_problem"]
    else:
        path = prog / "f/eval/c_admission.json"
        assert adm["admission"] == json.loads(path.read_text())
        assert adm["admission_record_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    if c_runs:
        assert by["c"]["status"] == "done"
    else:
        assert by["c"]["status"] == "not run" and "full tier" in by["c"]["reason"]
        assert "does not admit it: C is blocked" in r.stderr
    # F done: C runs, and the admission is not asked.
    root2 = _tree(tmp_path / "done")
    runs2 = tmp_path / "out2"
    (runs2 / "program").mkdir(parents=True)
    _gates_record(runs2 / "program", gates)
    (tmp_path / "admission.log").unlink()
    r = _run_all(root2, runs2, "eval", env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "run_c.sh" in (tmp_path / "done" / "calls.log").read_text()
    assert not (tmp_path / "admission.log").exists()


# ----------------------------------------------------------------- one writer, operator's stop


def _run_all_bg(root: Path, runs: Path, *args: str, env: dict | None = None):
    """run_all.sh in a session of its own (so a test can signal its process group, as a
    terminal's Ctrl-C or hangup does), its output to files."""
    out = open(root.parent / f"run_all-{time.time_ns()}.err", "w")  # noqa: SIM115
    p = subprocess.Popen(
        ["bash", str(root / "experiments/program/run_all.sh"), *args],
        stdout=subprocess.DEVNULL,
        stderr=out,
        start_new_session=True,
        env={
            **{k: v for k, v in _HOST_ENV.items() if k != "PYTHONPATH"},
            "HOME": str(root.parent),
            "PATH": f"{root / 'fakebin'}:{os.environ['PATH']}",
            "CARGO_TARGET_DIR": str(root.parent / "target"),
            "OAL_PYTHON": sys.executable,
            "OAL_RUNS": str(runs),
            **(env or {}),
        },
    )
    p.err_path = Path(out.name)  # type: ignore[attr-defined]
    out.close()
    return p


def _wait_for(path: Path, p: subprocess.Popen, limit: float = 120) -> None:
    t0 = time.time()
    while not path.exists():
        assert p.poll() is None, f"exited {p.returncode} before {path.name}"
        assert time.time() - t0 < limit, f"no {path.name}"
        time.sleep(0.05)


def _calls_of(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls.log"
    return [c.split()[0] for c in log.read_text().splitlines()] if log.exists() else []


def test_one_run_all_at_a_time_and_one_writer_of_the_steps_file(tmp_path):
    """Two run_all.sh at once: the second refuses (exit 2) before it builds, freezes, runs a
    gate or appends a line; so does a launch or a reconcile started by hand. The lock is the
    kernel's: once the first run_all has ended, the next runs."""
    marker, release = tmp_path / "a-running", tmp_path / "a-release"
    body = {"a": f'touch "{marker}"; while [ ! -e "{release}" ]; do sleep 0.1; done'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    first = _run_all_bg(root, runs, "dev")
    try:
        _wait_for(marker, first)
        steps = runs / "program/steps-dev.jsonl"
        before = steps.read_text()
        r = _run_all(root, runs, "dev")
        assert r.returncode == 2, r.stderr[-2000:]
        assert "one at a time; nothing was started" in r.stderr
        r = _run_all(root, runs, "dev", "--prepare")
        assert r.returncode == 2
        assert ln.main(["reconcile", "--steps", str(steps)]) == 2
        args = ["--steps", str(steps), "--name", "a", "--threads", "1", "--tier", "t"]
        assert ln.main([*args, "--", "true"]) == 2
        assert steps.read_text() == before and _calls_of(tmp_path) == ["run_a.sh"]
    finally:
        release.touch()
        first.wait(timeout=300)
    assert first.returncode == 0, first.err_path.read_text()[-3000:]
    assert _calls_of(tmp_path) == [f"run_{x}.sh" for x in "abfecd"]
    r = _run_all(root, runs, "dev", "--fresh")
    assert r.returncode == 0, r.stderr[-2000:]


def test_two_concurrent_launches_of_the_same_work_make_three_attempts_in_all(tmp_path):
    """two launchers of the same frozen work each saw the other's start as a live
    launcher and made three attempts each (six in all). Now the second refuses and appends
    nothing; one crash is recorded once."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    marker = tmp_path / "running"
    script, count = _counting_script(tmp_path, f'touch "{marker}"; sleep 1; exit 1')
    first = _launcher(steps, freeze, str(script))
    _wait_for(marker, first)
    second = _launcher(steps, freeze, str(script))
    _, err = second.communicate(timeout=120)
    assert second.returncode == 2 and "one writer at a time" in err
    first.communicate(timeout=120)
    assert first.returncode == 1 and _calls(count) == 3
    rows = _all_rows(steps)
    assert [r["status"] for r in rows] == ["started", "failed"]
    assert rows[1]["retries_spent"] == 3


def test_fresh_is_refused_under_an_evaluation_freeze(tmp_path):
    """--fresh would start the retry count of evaluation work again."""
    steps = tmp_path / "steps.jsonl"
    for rec in ({"fingerprint": "fp", "mode": "eval"}, {"fingerprint": "fp", "frozen": True}):
        freeze = tmp_path / "freeze.json"
        freeze.write_text(json.dumps(rec))
        with pytest.raises(ln.LaunchRefused, match="development only"):
            ln.launch(
                ["true"], steps=steps, name="a", threads=1, tier="t", freeze=freeze, fresh=True
            )
        assert not steps.exists()
    freeze.write_text(json.dumps({"fingerprint": "fp", "mode": "dev", "frozen": False}))
    row = ln.launch(["true"], steps=steps, name="a", threads=1, tier="t", freeze=freeze, fresh=True)
    assert row["status"] == "done"


def test_under_an_evaluation_freeze_the_tier_and_the_retries_are_the_plans(tmp_path, capsys):
    """A launcher called by hand under an evaluation freeze took any --retries (six: seven
    attempts) and any tier string (a new tier: a fresh budget of three). Now the entry gates
    run at G0-G6 and a study at its tier in plan.json (E at its locked tier), with the plan's
    two retries; anything else refuses (exit 2) before it runs or appends anything."""
    prog = tmp_path / "program"
    prog.mkdir()
    freeze = prog / "freeze.json"
    freeze.write_text(json.dumps({"fingerprint": "fp", "mode": "eval", "frozen": True}))
    steps = prog / "steps.jsonl"
    kw = {"steps": steps, "threads": 1, "freeze": freeze}
    # The gates come before the plan.
    assert ln.launch(["true"], name="gates", tier="G0-G6", **kw)["status"] == "done"
    with pytest.raises(ln.LaunchRefused, match="no a"):
        ln.launch(["true"], name="a", tier="full", **kw)
    plan = pl.make_plan(prog, "eval", 20, mem_gib=64)
    (prog / "plan.json").write_text(json.dumps(plan))
    a_tier = plan["experiments"]["a"]["tier"]
    before = steps.read_text()
    for name, tier, retries in (
        ("a", a_tier, 6),
        ("a", a_tier + " ", 2),
        ("a", "half", 2),
        ("gates", "G0", 2),
        ("gates", "G0-G6", 3),
    ):
        with pytest.raises(ln.LaunchRefused, match="the tier and the retries are the plan's"):
            ln.launch(["true"], name=name, tier=tier, retries=retries, **kw)
    args = ["--steps", str(steps), "--name", "a", "--threads", "1", "--freeze", str(freeze)]
    assert ln.main([*args, "--tier", a_tier, "--retries", "6", "--", "true"]) == 2
    assert "the tier and the retries are the plan's" in capsys.readouterr().err
    assert steps.read_text() == before
    assert ln.launch(["true"], name="a", tier=a_tier, **kw)["status"] == "done"
    # E runs at its locked tier (ruling E), not the plan's once it is locked.
    lock = pl.e_lock_path(prog, "eval")
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"tier": "64x6-E1"}))
    with pytest.raises(ln.LaunchRefused, match="plan's"):
        ln.launch(["true"], name="e", tier=plan["experiments"]["e"]["tier"], **kw)
    assert ln.launch(["true"], name="e", tier="64x6-E1", **kw)["status"] == "done"


def test_an_evaluation_runner_runs_only_as_a_study_of_run_all(tmp_path):
    """`run_a.sh eval` called by hand took no lock and recorded no attempt, so it could run
    beside run_all.sh and outside the count of attempts. Every evaluation runner now refuses
    (exit 2) unless it runs under a launcher holding the program lock run_all.sh took; a
    launcher holding a lock of its own is not enough. Development runs are unchanged."""
    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    prog.mkdir(parents=True)
    shutil.copy(PROGRAM / "common.sh", prog / "common.sh")
    (root / "python").symlink_to(REPO / "python")
    runner = prog / "run_x.sh"
    runner.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nsource "$(dirname "$0")/common.sh"\n'
        'program_init x "" "$@"\nprogram_require_clean\necho ran\n'
    )
    runner.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    runs = tmp_path / "out"
    lockfile = runs / "program" / "program.lock"
    lockfile.parent.mkdir(parents=True)
    steps = lockfile.parent / "steps.jsonl"
    env = {
        **{k: v for k, v in _HOST_ENV.items() if k not in ("PYTHONPATH", ln.LAUNCH_ENV)},
        "OAL_PYTHON": sys.executable,
        "OAL_RUNS": str(runs),
        "OAL_ALLOW_DIRTY": "1",
    }
    env.pop(ln.LOCK_ENV, None)
    r = subprocess.run([str(runner), "eval"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 2 and "only as a study of run_all.sh" in r.stderr, r.stderr
    assert "ran" not in r.stdout
    r = subprocess.run([str(runner), "dev"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0 and "ran" in r.stdout, r.stderr
    launcher = [sys.executable, "-m", "oal.program.launch", "--steps", str(steps), "--name",
                "x", "--threads", "1", "--tier", "t", "--", str(runner), "eval"]  # fmt: skip
    # A launcher with a lock of its own (no run_all.sh): refused.
    r = subprocess.run(
        launcher, capture_output=True, text=True, env=env, cwd=REPO / "python", check=False
    )
    assert r.returncode == 2 and "program lock run_all.sh holds" in r.stderr, r.stderr
    # Under the lock run_all.sh holds and hands to its launcher: it runs, counted under the
    # program's evaluation freeze. A probe found the hand-made handoff without --freeze ran
    # with any tier and retries, uncounted: refused.
    fd = os.open(lockfile, os.O_RDWR | os.O_CREAT, 0o644)
    (lockfile.parent / "freeze.json").write_text(json.dumps({"fingerprint": "fp-x"}))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = subprocess.run(
            launcher, capture_output=True, text=True, cwd=REPO / "python", check=False,
            env={**env, ln.LOCK_ENV: str(fd)}, pass_fds=(fd,),
        )  # fmt: skip
        assert r.returncode == 2 and "not counted under the program's evaluation freeze" in (
            r.stderr
        ), r.stderr
        freeze = ["--freeze", str(lockfile.parent / "freeze.json")]
        r = subprocess.run(
            [*launcher[:3], *freeze, *launcher[3:]], capture_output=True, text=True,
            cwd=REPO / "python", check=False, env={**env, ln.LOCK_ENV: str(fd)}, pass_fds=(fd,),
        )  # fmt: skip
        assert r.returncode == 0 and "ran" in r.stdout, r.stderr
        # Its launch id copied into a command it is not running: refused.
        start = next(x for x in _all_rows(steps)[::-1] if x["status"] == "started")
        r = subprocess.run(
            [str(runner), "eval"], capture_output=True, text=True, check=False,
            env={**env, ln.LAUNCH_ENV: start["launch_id"]},
        )  # fmt: skip
        assert r.returncode == 2 and "only as a study of run_all.sh" in r.stderr
    finally:
        os.close(fd)
    statuses = ["started", "failed"] * 2 + ["started", "done"]
    assert [x["status"] for x in _all_rows(steps)] == statuses


def test_a_kill_between_attempts_or_before_the_first_counts_no_attempt(tmp_path):
    """a whole-run kill while no attempt runs (the heartbeat says so) adds a crashed
    launch but no crashed attempt; without a heartbeat an attempt is assumed to have run. A
    kill inside an attempt, however early, is a crashed attempt: the heartbeat says it runs
    from its start."""
    steps = tmp_path / "steps.jsonl"
    dead = subprocess.Popen(["true"])
    dead.wait()
    infra = {"exit": 1, "classification": "infrastructure failure", "wall_s": 1.0, "cpu_s": 1.0}
    start = {"name": "f", "exit": None, "status": "started", "tier": "full", "pid": dead.pid}
    start |= {"launch_id": "L", "started_epoch": 1.0e9, "freeze_fingerprint": "fp-work"}
    steps.write_text(json.dumps(start) + "\n")
    beat = {"launch_id": "L", "alive_epoch": 1.0e9 + 3, "attempts_done": [infra, infra]}
    ln._write_atomic(ln.heartbeat_path(steps, "L"), {**beat, "running": None})
    rec = ln.work_record(steps, "f", "fp-work", "full")
    assert rec["spent"] == 2 and rec["spending"] == ["infrastructure failure"] * 2
    (crash,) = ln.reconcile(steps)
    assert crash["status"] == "crashed" and crash["between_attempts"] is True
    assert [a["classification"] for a in crash["attempts"]] == ["infrastructure failure"] * 2
    # The third attempt may still run.
    row = ln.launch(
        ["true"], steps=steps, name="f", threads=1, tier="full", freeze=_frozen(tmp_path)
    )
    assert row["status"] == "done" and row["retries_spent"] == 2
    # Killed at once inside its first attempt: a crashed attempt.
    steps2 = tmp_path / "two" / "steps.jsonl"
    steps2.parent.mkdir()
    p = _launcher(steps2, _frozen(tmp_path), "sh", "-c", "kill -9 $PPID; sleep 1")
    p.communicate(timeout=60)
    (crash,) = ln.reconcile(steps2)
    assert [a["classification"] for a in crash["attempts"]] == ["crashed"]
    assert crash["between_attempts"] is False


def test_rows_carry_their_freeze_and_a_done_row_counts_for_its_freeze_only(tmp_path):
    """A rehearsal found: after a new commit (another development freeze) run_all
    skipped every study as done in an earlier run, and gates and record rows carried no freeze.
    A done line counts for the freeze it ran under only, and every line, the not-run and C's
    admission lines included, names its freeze."""
    root = _tree(tmp_path, body={"f": "exit 3"})
    runs = tmp_path / "out"
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert _calls_of(tmp_path) == [f"run_{x}.sh" for x in "abfecd"]
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0 and _calls_of(tmp_path) == [f"run_{x}.sh" for x in "abfecd"]
    assert "done in an earlier run under this freeze" in r.stderr
    fz = root / "experiments" / "program" / "freeze.sh"
    fz.write_text(
        fz.read_text().replace(json.dumps(FREEZE), json.dumps({**FREEZE, "fingerprint": "fp-new"}))
    )
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert _calls_of(tmp_path) == [f"run_{x}.sh" for x in "abfecd"] * 2
    # eval: gates, a blocked F, C's admission refused and C not run, each under the freeze.
    prog = runs / "program"
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates, freeze_fingerprint="fp-new")
    py = _admission_python(tmp_path)
    r = _run_all(root, runs, "eval", env={"OAL_PYTHON": str(py), "ADMISSION_EXIT": "3"})
    assert r.returncode == 0, r.stderr[-3000:]
    rows = _all_rows(prog / "steps.jsonl")
    assert rows and all(x.get("freeze_fingerprint") == "fp-new" for x in rows), rows
    by = {x["name"]: x for x in rows if x["status"] != "started"}
    assert by["c-admission"]["status"] == "not admitted" and by["c-admission"]["exit"] == 3
    assert by["c"]["status"] == "not run"


def test_run_all_launches_a_refused_study_again(tmp_path):
    """Decision 1: a refusal is not final. F refused (exit 2) is launched by the next run_all,
    which then completes it; the refusal spent nothing and stays recorded."""
    count = tmp_path / "f-count"
    body = {"f": f'echo x >> "{count}"; [ "$(wc -l < "{count}")" -eq 1 ] && exit 2; exit 0'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)
    for _ in range(2):
        r = _run_all(root, runs, "eval")
        assert r.returncode == 0, r.stderr[-3000:]
    f = [x for x in _steps(prog / "steps.jsonl") if x["name"] == "f"]
    assert [(x["classification"], x["retries_spent"]) for x in f] == [("refused", 0), ("done", 0)]
    assert _calls(count) == 2


def _live_sleeps(tag: str) -> list[int]:
    """Processes running ``sleep <tag>`` (observed only, never signalled)."""
    out = []
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and (d / "cmdline").read_bytes() == f"sleep\0{tag}\0".encode():
                out.append(int(d.name))
        except OSError:
            continue
    return out


@pytest.mark.parametrize(
    ("target", "sig", "window"),
    [
        ("group", signal.SIGINT, False),  # Ctrl-C at the terminal
        ("group", signal.SIGHUP, False),  # the terminal closed
        ("run_all", signal.SIGTERM, False),
        ("launcher", signal.SIGTERM, False),
        ("launcher", signal.SIGINT, False),
        ("group", signal.SIGINT, True),  # under a contingency window's own `timeout`
    ],
)
def test_an_operators_stop_ends_the_study_and_stops_run_all_until_rerun(
    tmp_path, target, sig, window
):
    """the operator's SIGINT, SIGTERM or SIGHUP, to run_all's process
    group, to run_all or to the launcher alone, while A runs. The study's whole tree ends, A
    is recorded once as interrupted with that signal and spends no retry, and run_all starts
    nothing else (before, it went on to B, F, E, C and D, and A resumed after D). Rerun, it
    continues from A in the registered order."""
    marker, once = tmp_path / "a-running", tmp_path / "a-once"
    tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
    body = {"a": f'[ -e "{once}" ] || {{ touch "{once}" "{marker}"; sleep {tag}; }}'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    args, env = ["dev"], None
    if window:
        _dev_costs(runs / "program", a_s=0.00025, b_s=0.00025)
        args += ["--budget-minutes", "600", "--constraint", "synthetic: host reclaimed later"]
        env = {pl.MEM_OVERRIDE: "64"}
    p = _run_all_bg(root, runs, *args, env=env)
    try:
        _wait_for(marker, p)
        steps = runs / "program/steps-dev.jsonl"
        (start,) = [r for r in _all_rows(steps) if r["status"] == "started"]
        if target == "group":
            os.killpg(p.pid, sig)
        elif target == "run_all":
            os.kill(p.pid, sig)
        else:
            os.kill(start["pid"], sig)
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    err = p.err_path.read_text()
    assert p.returncode == 128 + sig, err[-3000:]
    assert "nothing else started; rerun the same command to continue" in err
    assert _calls_of(tmp_path) == ["run_a.sh"]
    assert _live_sleeps(tag) == []  # the study's tree ended
    rows = _all_rows(steps)
    assert [(r["name"], r["status"]) for r in rows] == [("a", "started"), ("a", "interrupted")]
    end = rows[1]
    assert end["operator_signal"] == sig.name and end["retries_spent"] == 0
    (a,) = end["attempts"]
    assert a["classification"] == "interrupted" and a["operator_signal"] == sig.name
    # Rerun: A first, then the rest in order; the interruption spent nothing.
    r = _run_all(root, runs, *args, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    letters = "abe" if window else "abfecd"  # the window omits the unmeasured F, C, D
    assert _calls_of(tmp_path) == ["run_a.sh"] + [f"run_{x}.sh" for x in letters]
    a_rows = [x for x in _all_rows(steps) if x["name"] == "a"]
    assert [x["status"] for x in a_rows] == ["started", "interrupted", "started", "done"]
    assert a_rows[-1]["retries_spent"] == 0


def test_an_operator_signal_ends_no_failure_as_an_interruption(tmp_path):
    """a signal the command did not end by leaves the attempt's own classification
    (an infrastructure failure still counts), with the signal beside it; no retry starts and
    the launch ends interrupted. A command that ignores the signal is killed after
    --kill-after seconds: the operator ended it, so it is interrupted."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    marker = tmp_path / "running"
    # Ignores SIGINT and fails on its own a moment later.
    script, count = _counting_script(tmp_path, f"trap '' INT; touch \"{marker}\"; sleep 2; exit 1")
    p = _launcher(steps, freeze, str(script))
    _wait_for(marker, p)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=120)
    assert p.returncode == -signal.SIGINT and _calls(count) == 1
    end = _all_rows(steps)[-1]
    first, stop = end["attempts"]
    assert first["classification"] == "infrastructure failure"
    assert first["operator_signal_received"] == "SIGINT" and "operator_signal" not in first
    assert stop["classification"] == "interrupted" and stop["operator_signal"] == "SIGINT"
    assert end["status"] == "interrupted" and end["retries_spent"] == 1
    # Ignored for good: killed after --kill-after, an interruption that spends nothing.
    steps2 = tmp_path / "two" / "steps.jsonl"
    marker.unlink()
    cmd = ["sh", "-c", f"trap '' INT TERM; touch \"{marker}\"; sleep 600 & wait; sleep 600"]
    p = subprocess.Popen(
        [sys.executable, "-m", "oal.program.launch", "--steps", str(steps2), "--name", "f",
         "--threads", "1", "--tier", "full", "--freeze", str(freeze), "--kill-after", "2",
         "--", *cmd],
        cwd=REPO / "python", stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    _wait_for(marker, p)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=120)
    assert p.returncode == -signal.SIGTERM and time.time() - t0 < 60
    (a,) = _all_rows(steps2)[-1]["attempts"]
    assert a["classification"] == "interrupted" and a["operator_signal"] == "SIGTERM"
    assert a["exit"] == -signal.SIGKILL and a["killed_after_s"] == 2


def test_a_signal_before_the_first_attempt_is_one_interrupted_launch(tmp_path, monkeypatch):
    """a signal from before the start line (here one the launcher's own early
    handler caught) records one interrupted launch with no attempt and no retry spent; three
    terminal closes never lock the work out."""
    steps = tmp_path / "steps.jsonl"
    kw = {"steps": steps, "name": "f", "threads": 1, "tier": "full", "freeze": _frozen(tmp_path)}
    for _ in range(3):
        monkeypatch.setattr(ln, "_EARLY", {"signal": "SIGHUP", "signal_epoch": time.time()})
        row = ln.launch(["false"], **kw)
        assert row["classification"] == "interrupted" and row["retries_spent"] == 0
        assert row["attempts"][0]["note"] == "interrupted before the attempt started"
    row = ln.launch(["true"], **kw)
    assert row["status"] == "done" and row["retries_spent"] == 0


def test_a_second_stop_spends_no_retry_and_three_never_lock_the_work_out(tmp_path):
    """The operator's Ctrl-C reaches a command that ignores SIGINT, so the operator sends
    SIGTERM, which ends it. Both signals are the operator's: the attempt is interrupted and
    spends no retry (it was an infrastructure failure, checked against the first signal
    only). Three such double stops, and a fourth launch still runs."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    marker = tmp_path / "running"
    script, count = _counting_script(
        tmp_path, f'[ "$n" -le 3 ] && {{ trap "" INT; touch "{marker}"; exec sleep 60; }}\nexit 0'
    )
    for n in (1, 2, 3):
        p = _launcher(steps, freeze, str(script))
        _wait_for(marker, p)
        p.send_signal(signal.SIGINT)
        time.sleep(0.5)
        assert p.poll() is None  # the command ignores SIGINT
        p.send_signal(signal.SIGTERM)
        p.communicate(timeout=120)
        assert p.returncode == -signal.SIGINT and _calls(count) == n
        end = _all_rows(steps)[-1]
        (a,) = end["attempts"]
        assert a["classification"] == "interrupted" and a["exit"] == -signal.SIGTERM
        assert a["operator_signal"] == "SIGINT" and a["operator_signals"] == ["SIGINT", "SIGTERM"]
        assert end["status"] == "interrupted" and end["retries_spent"] == 0
        marker.unlink()
    kw = {"steps": steps, "name": "f", "threads": 1, "tier": "full", "freeze": freeze}
    row = ln.launch([str(script)], **kw)
    assert row["status"] == "done" and row["retries_spent"] == 0 and _calls(count) == 4


def test_no_process_of_an_attempt_outlives_its_end_line(tmp_path):
    """The command exits at once on the operator's SIGTERM while a process it started ignores
    the signal. The launcher keeps the command unreaped, waits --kill-after seconds from the
    signal, kills what is left of its session and only then writes the end line, so nothing of
    the attempt writes after it. An attempt that ends by itself leaves nothing running either:
    what is left of its session gets SIGTERM, then SIGKILL."""
    steps = tmp_path / "steps.jsonl"
    freeze = _frozen(tmp_path)
    marker = tmp_path / "running"
    tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
    cmd = ["sh", "-c", f"(trap '' TERM; exec sleep {tag}) & touch \"{marker}\"; wait"]
    p = subprocess.Popen(
        [sys.executable, "-m", "oal.program.launch", "--steps", str(steps), "--name", "f",
         "--threads", "1", "--tier", "full", "--freeze", str(freeze), "--kill-after", "2",
         "--", *cmd],
        cwd=REPO / "python", stderr=subprocess.DEVNULL,
    )  # fmt: skip
    _wait_for(marker, p)
    while not _live_sleeps(tag):
        time.sleep(0.05)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    assert p.returncode == -signal.SIGTERM and time.time() - t0 < 60
    assert _live_sleeps(tag) == []
    (a,) = _all_rows(steps)[-1]["attempts"]
    assert a["classification"] == "interrupted" and a["exit"] == -signal.SIGTERM
    assert a["processes_left_at_end"] == 1 and a["left_killed_after_s"] == 2
    # Ended by itself, a process left behind is ended before the attempt is recorded.
    tag2 = f"{700 + time.time_ns() % 10**6 / 10**6:.6f}"
    kw = {"steps": tmp_path / "two.jsonl", "name": "f", "threads": 1, "tier": "full"}
    row = ln.launch(["sh", "-c", f"sleep {tag2} & exit 0"], **kw, kill_after=30)
    assert _live_sleeps(tag2) == [] and row["status"] == "done"
    (a,) = row["attempts"]
    assert a["processes_left_at_end"] == 1 and "left_killed_after_s" not in a


def test_a_process_that_left_the_attempts_session_is_ended_with_the_attempt(tmp_path):
    """A probe found: a process that leaves the attempt's session (setsid, a daemon) outlived
    the end line, though it carries the attempt's launch id. The launcher ends the live
    processes carrying that launch id too before it records the attempt."""
    tag = f"{800 + time.time_ns() % 10**6 / 10**6:.6f}"
    cmd = ["sh", "-c", f"setsid sleep {tag} & sleep 0.5; exit 0"]
    kw = {"steps": tmp_path / "steps.jsonl", "name": "f", "threads": 1, "tier": "full"}
    try:
        row = ln.launch(cmd, **kw, kill_after=30)
        assert _live_sleeps(tag) == [] and row["status"] == "done"
    finally:
        for pid in _live_sleeps(tag):  # this test's own sleep, should it have survived
            os.kill(pid, signal.SIGKILL)
    (a,) = row["attempts"]
    assert a["processes_left_at_end"] == 1 and "left_killed_after_s" not in a


def test_a_dead_launchers_attempt_is_ended_before_its_crash_is_recorded(tmp_path):
    """The launcher is killed (SIGKILL, as a kill of run_all's process group does) while its
    attempt runs in a session of its own, which the kill does not reach. reconcile (and so
    the next run_all) ends that attempt's processes first and then records the crash once;
    a launch without a reconcile ends them before its own attempt starts, so the same work
    never runs twice at once."""
    freeze = _frozen(tmp_path)
    for how in ("reconcile", "launch"):
        d = tmp_path / how
        d.mkdir()
        steps, marker = d / "steps.jsonl", d / "running"
        tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
        p = _launcher(steps, freeze, "sh", "-c", f'touch "{marker}"; exec sleep {tag}')
        _wait_for(marker, p)
        p.kill()
        p.wait(timeout=60)
        p.stderr.close()
        (orphan,) = _live_sleeps(tag)  # the attempt outlived its launcher
        kw = {"steps": steps, "name": "f", "threads": 1, "tier": "full", "freeze": freeze}
        if how == "reconcile":
            (crash,) = ln.reconcile(steps)
            assert _live_sleeps(tag) == [] and crash["status"] == "crashed"
            assert ln.reconcile(steps) == []
        else:
            check = ["sh", "-c", f"! [ -e /proc/{orphan} ]"]  # ended before it runs
            row = ln.launch(check, **kw)
            assert row["status"] == "done" and row["retries_spent"] == 1
            assert _live_sleeps(tag) == []


def test_an_orphans_session_is_signalled_only_when_shown_to_be_the_attempts(tmp_path):
    """reconcile ends an orphaned attempt only when its session is shown to be the attempt's:
    its leader alive with the recorded start time, or a process of it carrying the launch id
    (a session id is never reused while a process of the session lives). A leader with
    another start time is a reused pid, never signalled; processes of a session whose leader
    has ended and that carry no launch id refuse; this process's own session is never
    touched."""
    tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
    lead = subprocess.Popen(
        ["sh", "-c", f"sleep {tag} & exit 0"],
        start_new_session=True,
        env={**os.environ, ln.LAUNCH_ENV: "theirs"},
    )
    lead.wait()
    other = subprocess.Popen(["sleep", "300"], start_new_session=True)
    try:
        t0 = time.time()
        while not _live_sleeps(tag) and time.time() - t0 < 30:
            time.sleep(0.05)
        (pid,) = _live_sleeps(tag)
        info = {"session": lead.pid, "session_leader_start": 1}
        pids, why = ln.orphaned_session(info, "mine")
        assert pids == [] and "cannot be shown to be the attempt's" in why
        assert ln.orphaned_session(info, "theirs") == ([pid], None)
        start = ln.start_ticks(other.pid)
        reused = {"session": other.pid, "session_leader_start": start + 1}
        assert ln.orphaned_session(reused, None) == ([], None)
        ours = {"session": other.pid, "session_leader_start": start}
        assert ln.orphaned_session(ours, None) == ([other.pid], None)
        own = {"session": os.getsid(0), "session_leader_start": ln.start_ticks(os.getsid(0))}
        assert ln.orphaned_session(own, None) == ([], None)
    finally:
        # Both sessions were made here (start_new_session).
        for x in [*_live_sleeps(tag), other.pid]:
            os.kill(x, signal.SIGKILL)
        other.wait()


def test_a_stop_while_no_launch_runs_takes_effect_when_the_step_ends(tmp_path):
    """SIGTERM to run_all.sh alone while its build runs (no launch is running) waits for the
    build to end; run_all.sh then starts nothing, exits 143 and records no line for the stop,
    as the README and entry 146 say (before, they claimed a stop at any moment is recorded as
    an interrupted launch)."""
    marker = tmp_path / "building"
    root = _tree(tmp_path)
    cargo = root / "fakebin" / "cargo"
    cargo.write_text(cargo.read_text() + f'touch "{marker}"; sleep 3\n')
    runs = tmp_path / "out"
    p = _run_all_bg(root, runs, "dev")
    try:
        _wait_for(marker, p)
        t0 = time.time()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    assert p.returncode == 128 + signal.SIGTERM and time.time() - t0 > 1.5
    assert _calls_of(tmp_path) == []
    steps = runs / "program" / "steps-dev.jsonl"
    assert not steps.exists() or steps.read_text() == ""
    said = re.sub(r"\s+", " ", (PROGRAM / "README.md").read_text())
    assert "A stop that comes while no launch runs (during the build," in said
    assert "takes effect when that step ends" in said
    entry = re.sub(r"\s+", " ", (REPO / "docs/amendments-before-freeze.md").read_text())
    assert "outside a launch takes effect when its step ends and records no line" in entry


_BIND_STUB = """
import json, sys
from pathlib import Path
a = sys.argv[1:]
d = Path(a[a.index("--run-dir") + 1])
d.mkdir(parents=True, exist_ok=True)
b = d / "freeze-binding.json"
if b.exists():  # a development run of another build rebinds, keeping the old binding beside
    b.rename(d / "freeze-binding.old-build.json")
b.write_text(json.dumps({"fingerprint": "fp-new", "invocations": [1]}, indent=2) + "\\n")
runs = Path(a[a.index("--runs") + 1])
(runs / "freeze-dev.json").write_text(json.dumps({"fingerprint": "fp-new"}))
"""


def test_the_native_module_is_built_once_per_run_from_a_clean_commit(tmp_path):
    """A rehearsal found `run_all.sh --prepare` building the native wheel twice (run_all, then
    freeze.sh), and every evaluation runner built it again. A runner started by a run that
    built it from the same clean commit uses that build; uncommitted build inputs, or another
    commit, build it again."""
    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    prog.mkdir(parents=True)
    shutil.copy(PROGRAM / "common.sh", prog / "common.sh")
    (root / "crates").mkdir()
    (root / "crates" / "lib.rs").write_text("// v1\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "one"], check=True)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    builds = tmp_path / "maturin.log"
    (fake / "cargo").write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        'for b in oal oal-mission oal-judgment; do echo x > "$CARGO_TARGET_DIR/release/$b"; done\n'
    )
    (fake / "maturin").write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        f"open({str(builds)!r}, 'a').write('built\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'x = 1\\n')\n"
    )
    for p in fake.iterdir():
        p.chmod(0o755)
    # A run (run_all.sh) builds, then a runner it starts (freeze.sh, a study) builds again.
    child = (
        f'. "{prog}/common.sh"; PROGRAM_SPLIT=eval; PROGRAM_PY="{sys.executable}"; '
        'program_build; echo "$PROGRAM_NATIVE_SHA"'
    )
    script = f"{child} && bash -c '{child}'"
    env = {
        **{k: v for k, v in _HOST_ENV.items() if k not in ("PYTHONPATH", "OAL_BIN")},
        "HOME": str(tmp_path),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "CARGO_TARGET_DIR": str(tmp_path / "target"),
    }
    for k in ("PROGRAM_NATIVE_SHA", "PROGRAM_NATIVE_SOURCE"):
        env.pop(k, None)

    def run() -> list[str]:
        builds.unlink(missing_ok=True)
        r = subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, env=env, check=False
        )
        assert r.returncode == 0, r.stderr[-2000:]
        assert len(set(r.stdout.split())) == 1, r.stdout
        return builds.read_text().splitlines()

    assert run() == ["built"]
    # Nothing is kept across runs: the next run builds its own once.
    assert run() == ["built"]
    (root / "crates" / "lib.rs").write_text("// v2, not committed\n")
    assert run() == ["built", "built"]


def test_run_c_refusing_a_lock_leaves_the_run_directory_as_it_was(tmp_path):
    """A rehearsal found: run_c.sh dev refused an old learner lock with "nothing in it was
    changed" after program_freeze had rebound the directory. The binding is put back."""
    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    (prog / "frozen").mkdir(parents=True)
    for name in ("run_c.sh", "common.sh"):
        shutil.copy(PROGRAM / name, prog / name)
    (prog / "frozen/rstar.json").write_text(
        json.dumps({"schema": "oal.program.a.rstar/1", "rstar": "edf_pull"})
    )
    stub_c = "import sys\nprint('c_judgment refused: nothing in it was changed', file=sys.stderr)\n"
    _python_with(root, {"freeze.py": _BIND_STUB, "c_judgment.py": stub_c + "sys.exit(2)\n"})
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    fake = root / "fakebin"
    fake.mkdir()
    (fake / "cargo").write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        "for b in oal oal-mission oal-judgment; do\n"
        '    echo x > "$CARGO_TARGET_DIR/release/$b"; chmod +x "$CARGO_TARGET_DIR/release/$b"\n'
        "done\n"
    )
    (fake / "maturin").write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'x = 1\\n')\n"
    )
    for p in fake.iterdir():
        p.chmod(0o755)
    runs = tmp_path / "out"
    out = runs / "program/c/dev"
    out.mkdir(parents=True)
    old = json.dumps({"fingerprint": "fp-old", "invocations": [0]}, indent=2) + "\n"
    (out / "freeze-binding.json").write_text(old)
    (out / "learner_lock.json").write_text("{}")
    env = {
        **{k: v for k, v in _HOST_ENV.items() if k != "PYTHONPATH"},
        "HOME": str(tmp_path),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "CARGO_TARGET_DIR": str(tmp_path / "target"),
        "OAL_PYTHON": sys.executable,
        "OAL_RUNS": str(runs),
    }
    r = subprocess.run(
        ["bash", str(prog / "run_c.sh"), "dev", "--workers", "2"],
        capture_output=True, text=True, env=env, check=False, timeout=300,
    )  # fmt: skip
    assert r.returncode == 2, r.stderr[-3000:]
    assert "nothing in it was changed" in r.stderr
    assert sorted(p.name for p in out.iterdir()) == ["freeze-binding.json", "learner_lock.json"]
    assert (out / "freeze-binding.json").read_text() == old


# The table of states: what one study's launch records for each attempt outcome and kill
# point, and what the next run_all does with it. Driven through the real run_all.sh and
# launcher, with A a stand-in whose n-th call behaves as the n-th character of its sequence:
# 0 done, 3 blocked, 2 refused, 1 an infrastructure failure, h runs until it is stopped.
# Columns: A's sequence, the kill point (None: the run ends by itself; "kill": the whole run
# killed, as a power loss or an out-of-memory kill of its cgroup does; "int": the operator's
# Ctrl-C), A's lines after the first run_all and after the next, each (status,
# classification, retries spent), and A's calls in all.
_DONE = ("done", "done")
STATE_TABLE = {
    "done": ("0", None, [_DONE + (0,)], [], 1),
    "blocked": ("3", None, [("failed", "blocked", 0)], [], 1),
    "refused-then-done": ("20", None, [("failed", "refused", 0)], [_DONE + (0,)], 2),
    "failed-then-done": ("10", None, [_DONE + (1,)], [], 2),
    "failed-three-times": (
        "111",
        None,
        [("failed", "infrastructure failure", 3)],
        [("not run", "refused", 3)],
        3,
    ),
    "killed-in-first": ("h0", "kill", [], [("crashed", None, None), _DONE + (1,)], 2),
    "killed-in-third": (
        "11h",
        "kill",
        [],
        [("crashed", None, None), ("not run", "refused", 3)],
        3,
    ),
    "stopped-in-first": ("h0", "int", [("interrupted", "interrupted", 0)], [_DONE + (0,)], 2),
    "stopped-in-second": ("1h0", "int", [("interrupted", "interrupted", 1)], [_DONE + (1,)], 3),
}


@pytest.mark.parametrize("case", list(STATE_TABLE))
def test_the_table_of_states_of_a_launch_and_its_relaunch(tmp_path, case):
    """Each row of the table above. Only done and blocked are final: a refused, interrupted
    or crashed launch is launched again by the next run_all, and a launch whose three
    attempts are spent is not, leaving a not-run line. A kill or a stop starts nothing else;
    a launch that ended by itself goes on to B, F, E, C and D. Every other study runs once."""
    seq, kill, first, then, calls = STATE_TABLE[case]
    count, pidf, marker = tmp_path / "a-count", tmp_path / "a-pid", tmp_path / "a-running"
    tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
    arms = "".join(
        f"{i}) {f'touch {marker}; echo $$ > {pidf}; exec sleep {tag}' if c == 'h' else f'exit {c}'} ;;\n"
        for i, c in enumerate(seq, 1)
    )
    body = {"a": f'echo x >> "{count}"; n=$(wc -l < "{count}")\ncase $n in\n{arms}esac\nexit 9'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    prog = runs / "program"
    prog.mkdir(parents=True)
    gates = {g: {"status": "passed"} for g in ("G0", "G1", "G2", "G3", "G4", "G5", "G6")}
    _gates_record(prog, gates)
    steps = prog / "steps.jsonl"

    def a_lines() -> list[tuple]:
        return [
            (r["status"], r.get("classification"), r.get("retries_spent"))
            for r in _all_rows(steps)
            if r["name"] == "a" and r["status"] != "started"
        ]

    others = [f"run_{x}.sh" for x in "bfecd"]
    if kill is None:
        r = _run_all(root, runs, "eval")
        assert r.returncode == 0, r.stderr[-3000:]
    else:
        p = _run_all_bg(root, runs, "eval")
        try:
            _wait_for(marker, p)
            if kill == "kill":
                os.killpg(p.pid, signal.SIGKILL)  # run_all and its launcher, at once
                p.wait(timeout=60)
            else:
                os.killpg(p.pid, signal.SIGINT)
                p.wait(timeout=120)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        if kill == "kill":
            # The study runs on in its own session, which the kill did not reach.
            assert _live_sleeps(tag) == [int(pidf.read_text())]
        else:
            assert _live_sleeps(tag) == []
        assert p.returncode == (-signal.SIGKILL if kill == "kill" else 130)
    assert a_lines() == first
    assert [c for c in _calls_of(tmp_path) if c != "run_a.sh"] == ([] if kill else others)
    r = _run_all(root, runs, "eval")
    assert r.returncode == 0, r.stderr[-3000:]
    # The next run_all ended it before it recorded the crash and launched anything.
    assert _live_sleeps(tag) == []
    lines = a_lines()
    if kill == "kill":
        # The crash's attempts: those its heartbeat recorded, then the one it killed.
        crash = next(x for x in _all_rows(steps) if x["status"] == "crashed")
        assert [a["classification"] for a in crash["attempts"]][-1] == "crashed"
        assert len(crash["attempts"]) == seq.index("h") + 1
        lines = [(s, None, None) if s == "crashed" else (s, c, n) for s, c, n in lines]
    assert lines == first + then
    assert _calls(count) == calls
    assert sorted(c for c in _calls_of(tmp_path) if c != "run_a.sh") == sorted(others)
    # A third run_all calls A no more: its last line is final or its attempts are spent.
    r = _run_all(root, runs, "eval")
    assert r.returncode == 0, r.stderr[-3000:]
    assert _calls(count) == calls


def test_a_stopped_attempts_cpu_time_is_a_marked_lower_bound(tmp_path):
    """The operator's stop kills processes no ancestor reaps, so wait4 misses their CPU time:
    here a busy loop of a forked shell, while its parent waits. The attempt records the larger
    of wait4's and the sampled tree's CPU time, marked incomplete, and so do its end line and
    the report's cost of it."""
    steps = tmp_path / "steps.jsonl"
    marker = tmp_path / "running"
    cmd = ["sh", "-c", f'(while :; do :; done) & touch "{marker}"; wait']
    p = subprocess.Popen(
        [sys.executable, "-m", "oal.program.launch", "--steps", str(steps), "--name", "f",
         "--threads", "1", "--tier", "full", "--freeze", str(_frozen(tmp_path)),
         "--kill-after", "5", "--", *cmd],
        cwd=REPO / "python", stderr=subprocess.DEVNULL,
    )  # fmt: skip
    _wait_for(marker, p)
    time.sleep(2.5)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    end = _all_rows(steps)[-1]
    (a,) = end["attempts"]
    assert a["classification"] == "interrupted" and a["cpu_s_complete"] is False
    assert a["cpu_s_sampled_lower_bound"] >= 1.0 and a["cpu_s"] >= a["cpu_s_sampled_lower_bound"]
    assert end["cpu_s_complete"] is False and end["cpu_s"] == a["cpu_s"]
    # A launch that ended by itself keeps wait4's measure, complete.
    row = ln.launch(["true"], steps=tmp_path / "two.jsonl", name="f", threads=1, tier="full")
    assert row["cpu_s_complete"] is True and "cpu_s_complete" not in row["attempts"][0]


def test_run_f_uses_the_runs_native_build_caps_its_pools_and_leaves_nothing_on_refusal(tmp_path):
    """A rehearsal found run_f.sh building the native wheel again inside F's held-out attempt
    (it put python/ first on PYTHONPATH before program_build, so the run's build was not
    found), running uncapped math pools when called directly, and leaving an empty f/dev
    when the seed registry check refused it."""
    root = tmp_path / "root"
    prog = root / "experiments" / "program"
    (prog / "frozen").mkdir(parents=True)
    for name in ("run_f.sh", "common.sh"):
        shutil.copy(PROGRAM / name, prog / name)
    (prog / "frozen/rstar.json").write_text(
        json.dumps({"schema": "oal.program.a.rstar/1", "rstar": "edf_pull"})
    )
    (root / "crates").mkdir()
    (root / "crates" / "lib.rs").write_text("// v1\n")
    pools = tmp_path / "pools.json"
    stub_f = (
        "import json, os, sys\n"
        "keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS')\n"
        f"open({str(pools)!r}, 'w').write(json.dumps({{k: os.environ.get(k) for k in keys}}))\n"
    )
    stub_seeds = "import os, sys\nsys.exit(int(os.environ.get('SEEDS_EXIT', '0')))\n"
    _python_with(
        root,
        {
            "freeze.py": _BIND_STUB,
            "f_corpus.py": stub_f,
            "seeds.py": stub_seeds,
            "launch.py": "import sys\nsys.exit(0)\n",  # under-lock: run as a study of run_all
        },
    )
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "one"], check=True)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    builds = tmp_path / "maturin.log"
    (fake / "cargo").write_text(
        '#!/bin/sh\nmkdir -p "$CARGO_TARGET_DIR/release"\n'
        'for b in oal oal-mission oal-judgment; do echo x > "$CARGO_TARGET_DIR/release/$b"; done\n'
    )
    (fake / "maturin").write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys, zipfile\n"
        f"open({str(builds)!r}, 'a').write('built\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "with zipfile.ZipFile(out / 'oal_py-0-cp311-abi3-linux_x86_64.whl', 'w') as z:\n"
        "    z.writestr('oal_engine/__init__.py', 'x = 1\\n')\n"
    )
    for p in fake.iterdir():
        p.chmod(0o755)
    runs = tmp_path / "out"
    env = {
        **{k: v for k, v in _HOST_ENV.items() if k not in ("PYTHONPATH", "OAL_BIN")},
        "HOME": str(tmp_path),
        "PATH": f"{fake}:{os.environ['PATH']}",
        "CARGO_TARGET_DIR": str(tmp_path / "target"),
        "OAL_PYTHON": sys.executable,
        "OAL_RUNS": str(runs),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in (
        "PROGRAM_NATIVE_SHA",
        "PROGRAM_NATIVE_SOURCE",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env.pop(k, None)
    # run_all.sh builds, then launches run_f.sh eval: one build in all.
    script = (
        f'. "{prog}/common.sh"; PROGRAM_SPLIT=eval; PROGRAM_PY="{sys.executable}"; '
        f'program_build; export OAL_BIN; bash "{prog}/run_f.sh" eval --workers 2 --skip-dryrun'
    )
    r = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, env=env, check=False, timeout=300
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert builds.read_text().splitlines() == ["built"]
    # Called directly, F's worker processes get the single-threaded pools run_all.sh gives them.
    r = subprocess.run(
        ["bash", str(prog / "run_f.sh"), "dev", "--workers", "2", "--skip-dryrun"],
        capture_output=True, text=True, env=env, check=False, timeout=300,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr[-3000:]
    assert set(json.loads(pools.read_text()).values()) == {"1"}
    # Refused by the registry check: no output directory is left behind.
    shutil.rmtree(runs)
    r = subprocess.run(
        ["bash", str(prog / "run_f.sh"), "dev", "--workers", "2", "--skip-dryrun"],
        capture_output=True, text=True, env={**env, "SEEDS_EXIT": "2"}, check=False,
        timeout=300,
    )  # fmt: skip
    assert r.returncode == 2 and not (runs / "program" / "f" / "dev").exists()


def test_run_all_writes_its_pid_for_the_operators_stop_and_removes_it_on_exit(tmp_path):
    """A detached run_all (setsid -f) has no pid the operator can see, and stopping it by
    name is the pattern that kills unrelated processes. run_all.sh writes its pid beside the
    program lock while it holds it; SIGTERM to that pid stops the program, and the file is
    gone once run_all ends, stopped or done."""
    marker, once = tmp_path / "a-running", tmp_path / "a-once"
    tag = f"{600 + time.time_ns() % 10**6 / 10**6:.6f}"
    body = {"a": f'[ -e "{once}" ] || {{ touch "{once}" "{marker}"; sleep {tag}; }}'}
    root = _tree(tmp_path, body=body)
    runs = tmp_path / "out"
    pid_file = runs / "program" / "run_all.pid"
    p = _run_all_bg(root, runs, "dev")
    try:
        _wait_for(marker, p)
        assert int(pid_file.read_text()) == p.pid
        os.kill(int(pid_file.read_text()), signal.SIGTERM)
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    assert p.returncode == 128 + signal.SIGTERM, p.err_path.read_text()[-3000:]
    assert not pid_file.exists() and _live_sleeps(tag) == []
    r = _run_all(root, runs, "dev")
    assert r.returncode == 0, r.stderr[-3000:]
    assert not pid_file.exists()


def test_the_readme_says_the_load_warnings_for_a_and_e_describe_a_resume():
    """The plan's loaded-host warning reads the last development launch. After steps 4
    and 6 of the operator sequence A's and E's last launch is a short resume, so step 6 says
    that their warnings describe that resume, not the run whose cost the plan freezes."""
    said = re.sub(r"\s+", " ", (PROGRAM / "README.md").read_text())
    step6 = said[said.index("6. **Relock E's mask.**") : said.index("7. **Attestations.**")]
    assert (
        "The warnings for A and E describe their last launch, which after steps 4 and 6 is a "
        "resume, not the run whose cost the plan freezes." in step6
    )
