"""The development screen of deeper placement search (python/oal/explore/placement.py, ruling J).

Simulated, development, exploratory. Every episode these tests run is on an integration parent
(1000-1999): the screen's parents 10000-10029 are never run here.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from oal.explore import LABEL
from oal.explore import placement as pl

RULE = "edf_pull"


def _native():
    try:
        from oal.env import native_available
        from oal.program.f_corpus import oal_binary

        if not (native_available() and oal_binary().exists()):
            return False
        import oal_engine

        return hasattr(oal_engine.BatchEnv, "plan_row")
    except Exception:  # noqa: BLE001 - any import failure means "no native engine here"
        return False


native = pytest.mark.skipif(not _native(), reason="needs the native module and an oal binary")


# ----------------------------------------------------------------------------
# A pure-Python twin of the native planner, through snapshot, restore, re-key and step
# ----------------------------------------------------------------------------


def _key(b, i):
    return (int(b.keys[i, 1]), int(b.keys[i, 2]))


def _eligible(b, i, elig):
    return int(b.keys[i, 1]) in elig and int(b.valid[i].sum()) >= 2


def ref_plan(factory, blob, row, fixed, salts, elig, depth, rekey=True):
    """Candidates, the rule's choice and [candidate][salt] (share, hard, digest) of one row of
    the state ``blob``, valued as ``BatchEnv.plan_row`` values it. ``rekey=False`` is a
    deliberately leaky planner whose outer continuations run on the state's own future."""
    from oal.env import DecisionBatch

    env = factory(1)
    env.restore(0, blob)
    b = DecisionBatch.coerce(env.observe())
    r = int(np.asarray(env.rule_choices(RULE))[row])
    n = int(b.valid[row].sum())
    cands = ([-1] if r < 0 else []) + list(range(n))
    key = _key(b, row)
    leaves = [
        [
            ref_continuation(
                factory, blob, s if rekey else None, {**fixed, key: c}, depth - 1, salts, elig
            )
            for s in salts
        ]
        for c in cands
    ]
    return cands, r, leaves


def ref_continuation(factory, blob, salt, fixed, depth, salts, elig):
    from oal.env import DecisionBatch, outcome_rows

    env = factory(1)
    env.restore(0, blob)
    if salt is not None:
        env.reseed_future(0, salt)
    b = DecisionBatch.coerce(env.observe())
    first = True
    while len(b):
        ch = np.asarray(env.rule_choices(RULE), np.int16).copy()
        decided = dict(fixed) if first else {}
        snap = None
        for i in range(len(b)):
            k = _key(b, i)
            if first and k in fixed:
                ch[i] = fixed[k]
                continue
            if depth == 0 or not _eligible(b, i, elig):
                continue
            snap = snap if snap is not None else env.snapshot(0)
            cands, r, leaves = ref_plan(factory, snap, i, decided, salts, elig, depth)
            means = [np.mean([x[0] for x in v]) for v in leaves]
            bad = [any(x[1] > 0 for x in v) for v in leaves]
            pick = pl.pick_best(cands, means, bad, r)
            pick = r if pick is None else pick
            decided[k] = pick
            ch[i] = pick
        first = False
        b = env.step(ch)
    (o,) = outcome_rows(env.outcomes())
    return (float(o["split_share"]), int(o["hard_violations"]), str(o["digest"]))


def _setup(family, cut, parent):
    from oal.program.f_corpus import factory_for

    m = pl.manifest_for(family, cut, parent)
    elig = pl.eligible_assets(m)
    factory = factory_for(m, RULE, 1)
    env = factory(1)
    b = env.reset(np.array([parent], np.uint64))
    return m, elig, factory, env, b


def _native_leaves(p):
    return [
        [(s, h, d) for s, h, d in zip(ss, hh, dd, strict=True)]
        for ss, hh, dd in zip(p["shares"], p["hard"], p["digests"], strict=True)
    ]


# ----------------------------------------------------------------------------
# Pure rules
# ----------------------------------------------------------------------------


def test_every_output_says_simulated_development_exploratory():
    assert LABEL == "simulated, development, exploratory"
    doc = pl.__doc__
    assert "simulated, development, exploratory" in doc and "Outside the registered" in doc
    assert pl.SCREEN_PARENTS == tuple(range(10000, 10030))
    assert len(pl.CELLS) == 9 and pl.RETURN == "ample"
    assert pl.BLOCKS == {"A": (1, 2), "B": (3, 4)}
    assert pl.BOOTSTRAP == {
        "resamples": 50_000,
        "seed": 20261214,
        "generator": "PCG64",
        "confidence": 0.95,
    }
    assert pl.CUE_TREE == {"depth": 3, "min_leaf": 30, "bins": 8} and pl.SPLIT_SEED == 20261214


def test_the_tie_rule_prefers_the_rule_within_1e9_then_the_lowest_index():
    assert pl.pick_best([0, 1, 2], [0.5, 0.5, 0.5], [False] * 3, 2) == 2
    assert pl.pick_best([0, 1, 2], [0.5, 0.7, 0.6], [False] * 3, 2) == 1
    assert pl.pick_best([0, 1, 2], [0.7, 0.7 - 1e-10, 0.6], [False] * 3, 1) == 1
    assert pl.pick_best([0, 1, 2], [0.7, 0.7 - 2e-9, 0.6], [False] * 3, 1) == 0
    assert pl.pick_best([0, 1, 2], [0.6, 0.7, 0.7], [False] * 3, 0) == 1
    assert pl.pick_best([-1, 0, 1], [0.5, 0.5, 0.4], [False] * 3, -1) == -1


def test_unsafe_forks_are_excluded_and_an_empty_safe_menu_is_reported():
    assert pl.pick_best([0, 1, 2], [0.5, 0.9, 0.6], [False, True, False], 0) == 2
    # The rule's own choice is excluded when unsafe, even on a tie.
    assert pl.pick_best([0, 1, 2], [0.6, 0.6, 0.6], [True, False, False], 0) == 1
    assert pl.pick_best([0, 1], [0.5, 0.9], [True, True], 0) is None


def test_the_cue_picks_the_largest_strictly_positive_prediction_lowest_index_on_ties():
    class B:
        candidates = np.zeros((1, 4, 3))
        self_job = np.zeros((1, 2))

    b = B()
    b.candidates[0, :, 0] = [0.0, 1.0, 2.0, 2.0]
    # A tree on the candidate's first column: gain = +0.1 above 0.5, -0.1 below.
    tree = {
        "feature": 0,
        "threshold": 0.5,
        "left": {"value": -0.1, "n": 1},
        "right": {"value": 0.1, "n": 1},
    }
    assert pl.cue_pick(tree, b, 0, [0, 1, 2, 3], 0) == 1  # 1, 2, 3 tie: the lowest index
    flat = {"value": 0.0, "n": 1}
    assert pl.cue_pick(flat, b, 0, [0, 1, 2, 3], 0) == 0  # zero is not strictly positive
    neg = {"value": -1.0, "n": 1}
    assert pl.cue_pick(neg, b, 0, [0, 1, 2, 3], 2) == 2


# ----------------------------------------------------------------------------
# Parents
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("parent", [9999, 10030, 1000, 1999, 100000, 210000, 400000])
def test_the_screen_refuses_any_other_parent(parent):
    with pytest.raises(ValueError, match="not one of the screen's parents"):
        pl.check_screen_parent(parent)
    task = {
        "parent": parent,
        "family": "prereg_a1",
        "cut": "c02",
        "policy": "rstar",
        "screen": "development",
    }
    with pytest.raises(ValueError, match="not one of the screen's parents"):
        pl.run_task(task)


@pytest.mark.parametrize("parent", [10000, 10029, 999, 2000, 300000])
def test_trial_runs_refuse_every_parent_but_integration_ones(parent):
    with pytest.raises(ValueError, match="not an integration parent"):
        pl.check_trial_parent(parent)
    with pytest.raises(ValueError):
        pl.check_parent(parent, "trial")


def test_the_development_plan_is_the_fixed_matrix_only():
    with pytest.raises(ValueError, match="fixed matrix"):
        pl.make_plan("development", pl.SCREEN_PARENTS[:29], pl.CELLS, pl.POLICIES)
    with pytest.raises(ValueError, match="fixed matrix"):
        pl.make_plan("development", pl.SCREEN_PARENTS, pl.CELLS[:8], pl.POLICIES)
    with pytest.raises(ValueError, match="fixed matrix"):
        pl.make_plan("development", pl.SCREEN_PARENTS, pl.CELLS, pl.SEARCH)
    with pytest.raises(ValueError, match="not an integration parent"):
        pl.make_plan("trial", [1000, 10000], pl.CELLS, pl.POLICIES)


# ----------------------------------------------------------------------------
# The analysis
# ----------------------------------------------------------------------------


def _plan():
    return {
        "schema": pl.SCHEMA,
        "screen": "development",
        "parents": list(pl.SCREEN_PARENTS),
        "cells": [list(c) for c in pl.CELLS],
        "policies": list(pl.POLICIES),
        "rule": RULE,
        "build": {"oal_sha256": "x"},
    }


def _rows(plan, level, **override):
    """A complete synthetic matrix: ``level(policy, parent, family, cut)`` gives the share."""
    sha = pl.sha256_bytes(pl.canonical(plan))
    rows = []
    for p in plan["parents"]:
        for f, c in plan["cells"]:
            for pol in plan["policies"]:
                kind, block, _ = pl.parse_policy(pol)
                r = {
                    "schema": pl.SCHEMA,
                    "evidence": LABEL,
                    "screen": "development",
                    "plan_sha256": sha,
                    "parent": p,
                    "family": f,
                    "cut": c,
                    "policy": pol,
                    "split_share": level(pol, p, f, c),
                    "hard_violations": 0,
                    "replay_ok": True,
                    "inner_replay_ok": True,
                    "salts_used": list(pl.BLOCKS[block]) if kind == "search" else [],
                }
                for k in (
                    "focal_decisions",
                    "changed",
                    "outer_unsafe_excluded",
                    "outer_empty_safe",
                    "inner_decisions",
                    "inner_changed",
                    "inner_unsafe",
                    "inner_empty_safe",
                    "hard_violation_forks",
                    "continuations",
                    "reused",
                    "shadowed",
                    "rule_abstained",
                ):
                    r[k] = 0
                rows.append(r)
    return rows


def _levels(gain_a=0.08, gain_b=0.08, cue=0.02):
    def level(pol, p, f, c):
        noise = ((p * 7 + len(f) + int(c[1:])) % 5) * 0.004
        base = 0.6 + noise
        if pol.startswith("d2_"):
            return base + (gain_a if pol.endswith("A") else gain_b) + noise
        if pol.startswith("d1_"):
            return base + 0.02
        if pol.startswith("cue_"):
            return base + cue + noise / 2
        return base

    return level


def test_both_blocks_must_pass():
    plan = _plan()
    rep = pl.analyse(_rows(plan, _levels()), plan)
    assert rep["pass"] and rep["evidence"] == LABEL
    assert rep["blocks"]["A"]["depth2_gain_pp"]["estimate"] >= 5
    assert rep["blocks"]["A"]["depth_increment_pp"]["estimate"] > 0
    assert "approximate" in rep["blocks"]["A"]["cue_interval_note"]
    assert rep["bootstrap"]["resamples"] == 50_000 and rep["bootstrap"]["seed"] == 20261214
    # One block below five points fails the screen, whatever the other block shows.
    rep = pl.analyse(_rows(plan, _levels(gain_b=0.03)), plan)
    assert not rep["pass"] and rep["blocks"]["A"]["pass"] and not rep["blocks"]["B"]["pass"]
    assert rep["verdict"].startswith("fail")
    # Each block is judged on its own: block A failing leaves block B's own verdict alone.
    rep = pl.analyse(_rows(plan, _levels(gain_a=0.03)), plan)
    assert not rep["pass"] and not rep["blocks"]["A"]["pass"] and rep["blocks"]["B"]["pass"]
    # A local replay whose interval reaches 0 fails too.
    rep = pl.analyse(_rows(plan, _levels(cue=-0.01)), plan)
    assert not rep["pass"] and not rep["blocks"]["A"]["local_bar"]


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("hard_violations", 1, "hard violations in scored"),
        ("outer_empty_safe", 1, "empty safe menus"),
        ("inner_empty_safe", 2, "empty safe menus"),
        ("replay_ok", False, "did not replay"),
        ("inner_replay_ok", False, "did not replay"),
        ("salts_used", [0, 1, 2], "outside its block"),
    ],
)
def test_a_failure_anywhere_fails_the_screen(field, value, message):
    plan = _plan()
    rows = _rows(plan, _levels())
    target = next(r for r in rows if r["policy"] == "d2_A" and r["parent"] == 10003)
    target[field] = value
    rep = pl.analyse(rows, plan)
    assert not rep["pass"] and any(message in f for f in rep["failures"])


def test_the_rule_level_must_reconcile_with_the_frozen_sweep():
    plan = _plan()
    rows = _rows(plan, _levels())
    rstar = float(np.mean([r["split_share"] for r in rows if r["policy"] == "rstar"]))
    rec = {"contenders": [{"spec": RULE, "mean_split_share": rstar}]}
    assert pl.analyse(rows, plan, rec)["rstar_reconciliation"]["equal"]
    rec = {"contenders": [{"spec": RULE, "mean_split_share": rstar + 0.04}]}
    rep = pl.analyse(rows, plan, rec)
    assert not rep["pass"] and not rep["rstar_reconciliation"]["equal"]


def test_an_incomplete_or_foreign_matrix_is_never_analysed():
    plan = _plan()
    rows = _rows(plan, _levels())
    with pytest.raises(SystemExit, match="incomplete matrix"):
        pl.analyse(rows[:-1], plan)
    with pytest.raises(SystemExit, match="duplicate"):
        pl.analyse(rows + rows[:1], plan)
    other = dict(rows[0], parent=10030)
    with pytest.raises(ValueError, match="not one of the screen's parents"):
        pl.analyse(rows + [other], plan)
    mixed = [dict(r) for r in rows]
    mixed[5]["plan_sha256"] = "another build"
    with pytest.raises(SystemExit, match="another plan or build"):
        pl.analyse(mixed, plan)
    unlabelled = [dict(r) for r in rows]
    unlabelled[7]["evidence"] = "simulated"
    with pytest.raises(SystemExit, match="label"):
        pl.analyse(unlabelled, plan)
    with pytest.raises(SystemExit, match="trial rows have none"):
        pl.analyse(rows, dict(plan, screen="trial"))
    # A plan that is not the fixed matrix (a subset of cells or policies) is never analysed.
    fewer = dict(plan, cells=plan["cells"][:8])
    with pytest.raises(SystemExit, match="not the fixed matrix"):
        pl.analyse(rows, fewer)
    with pytest.raises(SystemExit, match="not the fixed matrix"):
        pl.analyse(rows, dict(plan, policies=list(pl.SEARCH)))


def test_the_cost_projection_reads_trial_rows_only_and_schedules_longest_first():
    assert pl.lpt_wall([4, 3, 3, 2, 2, 2], 2) == 8
    assert pl.lpt_wall([10, 1, 1], 4) == 10
    rows = [
        {"parent": 1000 + i, "family": f, "cut": c, "policy": pol, "cpu_seconds": 1.0 + i}
        for i in range(2)
        for f, c in pl.CELLS
        for pol in pl.SEARCH
    ]
    cost = pl.project_cost(rows, (8, 16))
    assert cost["missing"] == []
    # 30 parents x 9 cells x 7 policies, alternating 1 s and 2 s per task.
    assert cost["total_cpu_hours"] == pytest.approx(30 * 9 * 7 * 1.5 / 3600)
    assert cost["wall_hours"]["16"] <= cost["wall_hours"]["8"]
    # Rows from a second trial that measured the same task again count once.
    again = pl.project_cost(rows + [dict(rows[0], cpu_seconds=1e6)], (8, 16))
    assert again["total_cpu_hours"] == cost["total_cpu_hours"]
    assert again["measured_tasks"] == len(rows)
    with pytest.raises(ValueError, match="not an integration parent"):
        pl.project_cost([dict(rows[0], parent=10001)])


def test_a_search_task_a_trial_lacks_takes_the_other_blocks_time():
    rows = [
        {"parent": p, "family": f, "cut": c, "policy": pol, "task_cpu_seconds": 10.0 * (p - 999)}
        for p in (1000, 1001)
        for f, c in pl.CELLS
        for pol in pl.POLICIES
    ]
    full = pl.project_cost(rows)
    assert full["substituted"] == [] and sorted(full["wall_hours"]) == ["12", "16", "22", "8"]
    gone = ("prereg_a3", "c30", "d2_A")
    lacking = [
        r
        for r in rows
        if not (r["parent"] == 1001 and (r["family"], r["cut"], r["policy"]) == gone)
    ]
    cost = pl.project_cost(lacking)
    assert cost["substituted"] == ["1001/prereg_a3/c30/d2_A <- d2_B"]
    assert cost["missing"] == []
    # Block B's time of the same parent and cell stands in, so the total is unchanged here.
    assert cost["total_cpu_hours"] == pytest.approx(full["total_cpu_hours"])
    # Without the other block's row nothing is invented: the task cycles through the others.
    alone = [
        r
        for r in lacking
        if not (
            r["parent"] == 1001
            and r["cut"] == "c30"
            and r["family"] == "prereg_a3"
            and r["policy"] == "d2_B"
        )
    ]
    assert pl.project_cost(alone)["substituted"] == []


def test_tasks_start_longest_first():
    base = {"parent": 1000}
    tasks = [
        base | {"family": f, "cut": c, "policy": pol} for f, c in pl.CELLS for pol in pl.POLICIES
    ]
    order = sorted(tasks, key=pl._cost_rank)
    exp = [pl.expected_cpu(t["family"], t["cut"], t["policy"]) for t in order]
    assert exp == sorted(exp, reverse=True)
    assert (order[0]["cut"], pl.parse_policy(order[0]["policy"])[2]) == ("c30", 2)
    assert {t["policy"] for t in order[:6]} == {"d2_A", "d2_B"}
    # Depth 2 at ten minutes comes before depth 1 at thirty, which comes before depth 2 at two.
    first = {
        (t["cut"], pl.parse_policy(t["policy"])[2]): n for n, t in reversed(list(enumerate(order)))
    }
    assert first[("c10", 2)] < first[("c30", 1)] < first[("c02", 2)] < first[("c02", 0)]


def test_the_manifest_hash_does_not_depend_on_the_checkout():
    import hashlib

    from oal.program.f_corpus import REPO

    text = 'fleet = "{}/experiments/fleet/mixed.toml"\n'
    here = pl.manifest_sha256(text.format(REPO))
    assert here == hashlib.sha256(text.format("<repo>").encode()).hexdigest()
    assert here != pl.manifest_sha256(text.format("/another/checkout"))
    assert here != pl.manifest_sha256(text.format(REPO).replace("mixed", "uniform"))


def test_a_torn_last_line_is_dropped_and_damage_is_refused(tmp_path):
    rows = tmp_path / "rows.jsonl"
    good = [
        json.dumps({"parent": 1000, "family": "prereg_a1", "cut": "c02", "policy": p}) + "\n"
        for p in ("rstar", "d1_A")
    ]
    rows.write_text("".join(good) + '{"parent": 1000, "family": "pre')
    assert pl.repair_rows(rows) > 0
    assert rows.read_text() == "".join(good)
    assert pl.read_keys(rows) == {"1000/prereg_a1/c02/rstar", "1000/prereg_a1/c02/d1_A"}
    assert pl.repair_rows(rows) == 0
    rows.write_text(good[0] + good[0])
    with pytest.raises(SystemExit, match="twice"):
        pl.read_keys(rows)
    rows.write_text(good[0] + "not a row\n" + good[1])
    with pytest.raises(SystemExit, match="damaged"):
        pl.repair_rows(rows)


def test_one_runner_per_output_directory(tmp_path):
    held = pl.lock_out(tmp_path)
    try:
        with pytest.raises(SystemExit, match="another runner"):
            pl.run_matrix(tmp_path, {"screen": "trial"}, 1)
    finally:
        held.close()
    pl.lock_out(tmp_path).close()


def _children(pid: int) -> list[int]:
    kids = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[1]) == pid:
            kids.append(int(stat.parent.name))
    return kids


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


@native
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_killed_run_resumes_without_loss_or_duplication(tmp_path):
    """The runner is killed (SIGKILL, its own PID only) while its workers are busy, with a row
    half appended; its workers die with it, and the same command resumed completes the matrix
    with every row once, the rows written before the kill untouched, and the same outcomes as
    an uninterrupted run. The test kills only the process it started itself."""
    import os
    import signal
    import subprocess
    import time

    parents, cells = [1000, 1001], [("prereg_a2", "c02"), ("prereg_a3", "c02")]
    policies = list(pl.SEARCH)
    out = tmp_path / "killed"
    cmd = [sys.executable, "-m", "oal.explore.placement", "trial"]
    cmd += [
        "--parents",
        ",".join(map(str, parents)),
        "--cells",
        ",".join(f"{f}/{c}" for f, c in cells),
    ]
    cmd += ["--policies", ",".join(policies), "--out", str(out), "--workers", "2"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    log = (tmp_path / "killed.log").open("w")
    proc = subprocess.Popen(
        cmd,
        cwd=Path(pl.__file__).parents[2],
        env=env,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    rows_path = out / "rows.jsonl"
    try:
        deadline = time.monotonic() + 300
        while not (rows_path.exists() and rows_path.read_text().count("\n") >= 1):
            assert proc.poll() is None, (tmp_path / "killed.log").read_text()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        workers = _children(proc.pid)
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=60)
        # Its workers do not outlive it.
        deadline = time.monotonic() + 30
        while any(_alive(w) for w in workers) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert workers and not any(_alive(w) for w in workers)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the test's own process group, if anything is left
        except ProcessLookupError:
            pass
        log.close()
    total = len(parents) * len(cells) * len(policies)
    before = rows_path.read_text()
    assert 1 <= before.count("\n") < total
    # A row half appended when the runner died.
    with rows_path.open("a") as fh:
        fh.write('{"evidence": "simulated, development, exploratory", "parent": 10')
    plan = pl.make_plan("trial", parents, cells, policies)
    assert pl.run_matrix(out, plan, 2)
    after = rows_path.read_text()
    assert after.startswith(before)
    rows = pl.load_rows(rows_path)
    keys = [pl.task_key(r["parent"], r["family"], r["cut"], r["policy"]) for r in rows]
    assert len(keys) == len(set(keys)) == total
    assert all(r["replay_ok"] and r["inner_replay_ok"] for r in rows)
    assert all(0 < r["worker_peak_rss_mib"] < 1024 for r in rows)
    # The same outcomes as a run that was never interrupted.
    straight = tmp_path / "straight"
    assert pl.run_matrix(straight, plan, 2)
    timing = {"seconds", "cpu_seconds", "task_cpu_seconds", "worker_peak_rss_mib"}
    ref = {
        pl.task_key(r["parent"], r["family"], r["cut"], r["policy"]): r
        for r in pl.load_rows(straight / "rows.jsonl")
    }
    for r, k in zip(rows, keys, strict=True):
        assert {f: v for f, v in r.items() if f not in timing} == {
            f: v for f, v in ref[k].items() if f not in timing
        }


# ----------------------------------------------------------------------------
# The cue model: fitted on one half, replayed closed-loop on the other only
# ----------------------------------------------------------------------------


def test_each_cue_tree_is_replayed_only_on_parents_it_was_not_fitted_on(tmp_path):
    parents = list(range(1000, 1010))
    plan = {"parents": parents, "cells": [list(c) for c in pl.CELLS]}
    rng = np.random.default_rng(3)
    for p in parents:
        for f, c in pl.CELLS:
            x = rng.normal(size=(40, 3))
            pl.write_npz(
                pl.traj_path(tmp_path, "d2_A", f, c, p),
                x=x,
                gain=np.where(x[:, 0] > 0, 0.01, -0.01) + (p % 2) * 1e-3,
                barrier=np.zeros(40, np.int64),
            )
    cue = pl.fit_cues(tmp_path, plan, "A")
    assert cue["evidence"] == LABEL
    trained = [set(f["train_parents"]) for f in cue["folds"]]
    assert trained[0].isdisjoint(trained[1]) and trained[0] | trained[1] == set(parents)
    for p in parents:
        h = cue["fit_on_half_for"][str(p)]
        assert p not in cue["folds"][h]["train_parents"]
        assert p in cue["folds"][h]["replay_parents"]
        assert pl.cue_model_for(cue, p) is cue["folds"][h]["tree"]
    # The halves are the keyed split of the sorted parents.
    from oal.explore.bounds import halves

    assert [p for p, h in zip(parents, halves(10, 20261214), strict=True) if h == 0] == cue[
        "folds"
    ][0]["train_parents"]
    # A tree that was fitted on the parent it would replay is refused.
    bad = json.loads(json.dumps(cue))
    p = parents[0]
    bad["fit_on_half_for"][str(p)] = 1 - bad["fit_on_half_for"][str(p)]
    with pytest.raises(ValueError, match="fitted on that parent"):
        pl.cue_model_for(bad, p)


@native
def test_the_cue_policy_is_replayed_closed_loop_from_local_features():
    m = pl.manifest_for("prereg_a2", "c10", 1001)
    base = pl.screen_episode(m, 1001, RULE, "rstar")
    never = pl.screen_episode(m, 1001, RULE, "cue_A", tree={"value": -0.5, "n": 1})
    assert never["digest"] == base["digest"] and never["changed"] == 0
    assert never["focal_decisions"] > 0 and never["salts_used"] == []
    # A tree that always predicts a gain leaves the rule at every eligible decision, and the
    # episode continues from the choices it made: the recorded choices replay to its end.
    always = pl.screen_episode(m, 1001, RULE, "cue_A", tree={"value": 0.5, "n": 1})
    assert always["changed"] > 0 and always["continuations"] == 0
    assert always["digest"] != base["digest"]
    rep = pl.replay(m, 1001, RULE, always["choices"])
    assert rep["digest"] == always["digest"]


# ----------------------------------------------------------------------------
# Native planning against the Python twin
# ----------------------------------------------------------------------------


@native
@pytest.mark.parametrize("family", ["prereg_a2", "prereg_a3"])
def test_replay_identity_of_both_levels_against_the_python_twin(family):
    """Every candidate value of the native planner, depth 1 and depth 2, equals the Python
    twin's to the digest, at every eligible row of the first barriers, including rows that
    share a barrier (earlier choices fixed)."""
    parent = 1000
    _m, elig, factory, env, b = _setup(family, "c02", parent)
    es = set(elig)
    checked = {1: 0, 2: 0}
    shared_barrier = False
    for _barrier in range(3):
        ch = np.asarray(env.rule_choices(RULE), np.int16).copy()
        rows = [i for i in range(len(b)) if _eligible(b, i, es)]
        shared_barrier |= len(rows) >= 2
        fixed_rows, fixed_keys = [], {}
        blob = env.snapshot(0)
        for i in rows:
            for depth in (1, 2):
                p = env.plan_row(0, i, fixed_rows, RULE, [1, 2], elig, depth)
                cands, r, leaves = ref_plan(factory, blob, i, fixed_keys, (1, 2), es, depth)
                assert p["candidates"] == cands and p["rule"] == r == int(ch[i])
                assert _native_leaves(p) == leaves
                checked[depth] += 1
            pick = int(p["pick"])
            fixed_rows.append((i, pick))
            fixed_keys[_key(b, i)] = pick
            ch[i] = pick
        b = env.step(ch)
    assert checked[1] >= 3 and checked[2] >= 3 and shared_barrier


@native
def test_salt_agreement_and_the_rules_own_path_change_no_value():
    _m, elig, _factory, env, b = _setup("prereg_a3", "c10", 1001)
    es = set(elig)
    seen = 0
    for _ in range(4):
        ch = np.asarray(env.rule_choices(RULE), np.int16).copy()
        for i in [i for i in range(len(b)) if _eligible(b, i, es)][:1]:
            a = env.plan_row(0, i, [], RULE, [1, 2], elig, 2)
            z = env.plan_row(0, i, [], RULE, [1, 2], elig, 2, reuse=False)
            assert z["stats"]["reused"] == z["stats"]["shadowed"] == 0
            assert a["stats"]["reused"] > 0 and a["stats"]["shadowed"] > 0
            for k in ("candidates", "shares", "hard", "digests", "means", "unsafe", "pick"):
                assert a[k] == z[k]
            for k in ("continuations", "rule_rollouts", "inner_decisions", "reseeds"):
                assert a["stats"][k] == z["stats"][k]
            seen += 1
        b = env.step(ch)
    assert seen >= 2


@native
def test_the_realized_future_never_reaches_a_selection():
    """At a state whose candidate values depend on the future, the values the planner gives are
    the same whatever future the scored state itself carries (its own salt 0, or another), at
    both depths. A planner that let its outer continuation run on the state's own future (the
    Python twin with ``rekey=False``) changes with it, so this test fails on such a leak."""
    _m, elig, factory, env, b = _setup("prereg_a2", "c10", 1001)
    es = set(elig)
    row = next(i for i in range(len(b)) if _eligible(b, i, es))
    p0 = {d: env.plan_row(0, row, [], RULE, [1, 2], elig, d) for d in (1, 2)}
    # The values depend on the future at this state: the two blocks see different shares.
    pb = env.plan_row(0, row, [], RULE, [3, 4], elig, 1)
    assert p0[1]["shares"] != pb["shares"]
    blob0 = env.snapshot(0)
    for other in (77, 3):
        env.reseed_future(0, other)
        env.observe()
        for d in (1, 2):
            p = env.plan_row(0, row, [], RULE, [1, 2], elig, d)
            assert _native_leaves(p) == _native_leaves(p0[d]) and p["pick"] == p0[d]["pick"]
        # The leaky twin sees the state's own future and so changes with it.
        env.restore(0, blob0)
        env.reseed_future(0, other)
        env.observe()
        leaky_other = ref_plan(factory, env.snapshot(0), row, {}, (1, 2), es, 1, rekey=False)
        leaky_own = ref_plan(factory, blob0, row, {}, (1, 2), es, 1, rekey=False)
        honest = ref_plan(factory, blob0, row, {}, (1, 2), es, 1)
        assert honest[2] == _native_leaves(p0[1])
        assert leaky_other[2] != leaky_own[2]
        env.restore(0, blob0)
        env.observe()
    # Salt 0 can never be in a block.
    with pytest.raises(ValueError, match="salt 0"):
        env.plan_row(0, row, [], RULE, [0, 1], elig, 1)


@native
def test_earlier_choices_at_a_barrier_stay_fixed_and_order_is_enforced():
    _m, elig, factory, env, b = _setup("prereg_a3", "c02", 1000)
    es = set(elig)
    rows = [i for i in range(len(b)) if _eligible(b, i, es)]
    assert len(rows) >= 2
    first, second = rows[0], rows[1]
    n_first = int(b.valid[first].sum())
    plans = [env.plan_row(0, second, [(first, c)], RULE, [1, 2], elig, 1) for c in range(n_first)]
    blob = env.snapshot(0)
    for c, p in enumerate(plans):
        ref = ref_plan(factory, blob, second, {_key(b, first): c}, (1, 2), es, 1)
        assert _native_leaves(p) == ref[2]
    # The fixed choice is applied: different earlier choices give different continuations.
    assert len({tuple(tuple(d) for d in p["digests"]) for p in plans}) > 1
    with pytest.raises(ValueError, match="does not come before"):
        env.plan_row(0, first, [(second, 0)], RULE, [1, 2], elig, 1)
    nonfocal = next((i for i in range(len(b)) if not _eligible(b, i, es)), None)
    if nonfocal is not None:
        with pytest.raises(ValueError, match="not eligible"):
            env.plan_row(0, nonfocal, [], RULE, [1, 2], elig, 1)


@native
def test_a_trial_matrix_writes_rows_first_resumes_by_key_and_replays(tmp_path, capsys):
    plan = pl.make_plan("trial", [1000, 1001], [("prereg_a3", "c02")], list(pl.POLICIES))
    assert plan["evidence"] == LABEL and plan["build"]["oal_engine_sha256"]
    assert pl.run_matrix(tmp_path, plan, 2)
    rows = pl.load_rows(tmp_path / "rows.jsonl")
    assert len(rows) == 2 * 7
    assert all(r["evidence"] == LABEL and r["screen"] == "trial" for r in rows)
    assert all(r["replay_ok"] and r["inner_replay_ok"] for r in rows)
    assert all(r["hard_violations"] == 0 for r in rows)
    for r in rows:
        kind, block, _depth = pl.parse_policy(r["policy"])
        if kind == "search":
            assert set(r["salts_used"]) == set(pl.BLOCKS[block])
        else:
            assert r["salts_used"] == []
        if kind == "cue":
            cue = json.loads((tmp_path / "cue" / f"{block}.json").read_text())
            fold = cue["folds"][r["cue_fit_on_half"]]
            assert r["parent"] in fold["replay_parents"]
            assert r["parent"] not in fold["train_parents"]
    # A rerun finds every key written and runs nothing; the progress shows no outcome.
    capsys.readouterr()
    assert pl.run_matrix(tmp_path, plan, 2)
    err = capsys.readouterr().err
    assert "0 to run" in err and "split" not in err and not re.search(r"\d\.\d", err)
    assert len(pl.load_rows(tmp_path / "rows.jsonl")) == 2 * 7
    # The same task run again gives the same row.
    t = {
        "parent": 1001,
        "family": "prereg_a3",
        "cut": "c02",
        "policy": "d2_B",
        "screen": "trial",
        "rule": RULE,
        "plan_sha256": rows[0]["plan_sha256"],
        "out": str(tmp_path / "again"),
    }
    again = pl.run_task(t)
    old = next(r for r in rows if r["parent"] == 1001 and r["policy"] == "d2_B")
    for k in ("digest", "split_share", "choices_sha256", "continuations", "candidate_rows"):
        assert again[k] == old[k]
    # A resume under another plan or build is refused.
    other = dict(plan, blocks={"A": [1, 2], "B": [5, 6]})
    with pytest.raises(SystemExit, match="another plan or build"):
        pl.run_matrix(tmp_path, other, 1)
    # A trial matrix has no analysis.
    with pytest.raises(SystemExit, match="trial rows have none"):
        pl.analyse(rows, plan)
    assert Path(tmp_path / "plan.json").exists()
