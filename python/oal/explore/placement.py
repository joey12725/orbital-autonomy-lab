"""Development screen of deeper placement search, ruling J (simulated, development, exploratory).

Outside the registered analyses of OAL-CPU-01 (deviation entry 104): one CPU screen on the 30
``split_dev`` parents 10000-10029 that decides only whether a separately registered rental
could be considered. Every row, file and printed line says simulated, development, exploratory.
The design, the reconciliation of the rule's level and the cost are in
``docs/placement-screen.md``.

The fixed matrix (ruling J, step 1): parents 10000-10029, the three ``prereg-a`` families x the
2-, 10- and 30-minute cuts, ample return only (nine cells), and seven policies per cell:

- ``rstar``: the frozen rule R* (``experiments/program/frozen/rstar.json``) alone.
- ``d1_A``, ``d1_B``: one-step lookahead (depth 1), choosing on salt block A {1, 2} or B {3, 4}.
- ``d2_A``, ``d2_B``: depth 2. At every eligible decision (an island node of role D, E or F
  with at least two valid actions) each candidate is valued by continuations re-keyed with each
  salt of the block **before they advance**; a continuation itself plans every later eligible
  decision by one-step lookahead with the same block, with R* beyond each inner choice. Earlier
  choices at a simultaneous barrier stay fixed, unsafe forks (a hard violation under any salt of
  the block) are excluded, a tie within 1e-9 keeps the rule and then the lowest index, and an
  empty safe menu is recorded as a failed screen (the rule's choice is applied so the trajectory
  completes). The planning itself is native (``oal_batch::placement``, through
  ``BatchEnv.plan_row``); it never reads the future of the trajectory it plans for.
- ``cue_A``, ``cue_B``: one local cue tree per block (step 4), fitted on that block's depth-2
  candidate gains over the rule on one keyed half of the parents and replayed closed-loop on the
  other half, both ways. It sees only the candidate's columns, their difference from the rule's
  candidate and the node's ``self_job`` block.

The scored trajectory always runs on the realized future (salt 0), which no selection reads.

``python -m oal.explore.placement run --out DIR`` runs that matrix once, resumable by (parent,
cell, policy): a rerun skips the keys already written and prints counts only, never a share.
Raw rows are written first; the analysis (``analyse``) is written only when the matrix is
complete, and refuses anything else. ``trial`` runs the same code on integration parents
(1000-1999) only, and ``cost`` projects the matrix's cost from trial rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from oal.explore import LABEL
from oal.explore.bounds import fit_tree, halves, predict_tree
from oal.explore.rollout import features

SCHEMA = "oal.explore.placement-screen/1"
SCREEN_PARENTS = tuple(range(10000, 10030))
TRIAL_RANGE = (1000, 2000)  # integration parents, for trial runs and the cost estimate
FAMILIES = ("prereg_a1", "prereg_a2", "prereg_a3")
CUTS = ("c02", "c10", "c30")
RETURN = "ample"
CELLS = tuple((f, c) for f in FAMILIES for c in CUTS)
BLOCKS = {"A": (1, 2), "B": (3, 4)}
SEARCH = ("rstar", "d1_A", "d2_A", "d1_B", "d2_B")
CUE = ("cue_A", "cue_B")
POLICIES = SEARCH + CUE
ROLES = ("D", "E", "F")
TOL = 1e-9
CUE_TREE = {"depth": 3, "min_leaf": 30, "bins": 8}
SPLIT_SEED = 20261214
BOOTSTRAP = {"resamples": 50_000, "seed": 20261214, "generator": "PCG64", "confidence": 0.95}
PASS_GAIN_PP = 5.0
EXPECTED_RULE = "edf_pull"
# Mean CPU seconds of one task by (cut, depth) and family, measured on integration parents
# 1000-1003 with the merged engine (docs/placement-screen.md, Cost). Used only to start the
# longest tasks first; depth 0 is R* and the cue replays.
TASK_CPU_HINT = {
    ("c30", 2): {"prereg_a1": 570.0, "prereg_a2": 1450.0, "prereg_a3": 1760.0},
    ("c10", 2): {"prereg_a1": 24.0, "prereg_a2": 39.0, "prereg_a3": 37.0},
    ("c30", 1): {"prereg_a1": 1.7, "prereg_a2": 3.1, "prereg_a3": 3.5},
    ("c10", 1): {"prereg_a1": 0.26, "prereg_a2": 0.38, "prereg_a3": 0.49},
    ("c02", 2): {"prereg_a1": 0.10, "prereg_a2": 0.29, "prereg_a3": 0.28},
    ("c02", 1): {"prereg_a1": 0.02, "prereg_a2": 0.11, "prereg_a3": 0.11},
}


# ----------------------------------------------------------------------------
# Parents, policies and identity
# ----------------------------------------------------------------------------


def check_screen_parent(parent: int) -> None:
    """The screen runs exactly the 30 ``split_dev`` parents 10000-10029 and nothing else."""
    if int(parent) not in SCREEN_PARENTS:
        raise ValueError(f"parent {parent} is not one of the screen's parents 10000-10029")


def check_trial_parent(parent: int) -> None:
    """Trial runs use integration parents only, so the screen is not looked at early."""
    lo, hi = TRIAL_RANGE
    if not lo <= int(parent) < hi:
        raise ValueError(f"parent {parent} is not an integration parent {lo}-{hi - 1}")


def check_parent(parent: int, screen: str) -> None:
    if screen == "development":
        check_screen_parent(parent)
    elif screen == "trial":
        check_trial_parent(parent)
    else:
        raise ValueError(f"unknown screen kind {screen!r}")


def parse_policy(policy: str) -> tuple[str, str | None, int]:
    """``(kind, block, depth)``: kind is ``rstar``, ``search`` or ``cue``."""
    if policy == "rstar":
        return "rstar", None, 0
    kind, _, block = policy.partition("_")
    if block in BLOCKS and kind in ("d1", "d2"):
        return "search", block, int(kind[1])
    if block in BLOCKS and kind == "cue":
        return "cue", block, 0
    raise ValueError(f"unknown policy {policy!r}; known: {POLICIES}")


def family_file(family: str) -> str:
    from oal.program.f_corpus import REPO

    return str(REPO / "scenarios" / "families" / "prereg-a" / f"{family.replace('_', '-')}.toml")


def frozen_rule() -> tuple[str, dict]:
    """R* as frozen by Experiment A's development sweep, and that record."""
    from oal.program.f_corpus import PROGRAM

    rec = json.loads((PROGRAM / "frozen" / "rstar.json").read_text())
    return rec["rstar"], rec


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_identity() -> dict:
    """What must be the same for every row of one matrix: the ``oal`` binary that generates
    the manifests, the compiled native module that runs them, the frozen rule, the family files
    and the analysis code."""
    from oal.program import freeze
    from oal.program.f_corpus import PROGRAM, REPO, oal_binary

    native = freeze.native_module()
    code = {
        p.name: sha256_bytes(p.read_bytes())
        for p in sorted((REPO / "python" / "oal" / "explore").glob("*.py"))
    }
    return {
        "oal_sha256": freeze.binary_sha256(oal_binary()),
        "oal_engine_sha256": native.get("sha256"),
        "schema_digest": native.get("schema_digest"),
        "rstar_json_sha256": sha256_bytes((PROGRAM / "frozen" / "rstar.json").read_bytes()),
        "families_sha256": {f: sha256_bytes(Path(family_file(f)).read_bytes()) for f in FAMILIES},
        "explore_code_sha256": freeze.digest(code),
    }


def eligible_assets(manifest: str) -> list[int]:
    from oal.program.f_corpus import role_assets

    return sorted(int(a) for r, a in role_assets(manifest).items() if r in ROLES)


def manifest_sha256(manifest: str) -> str:
    """The manifest's SHA-256 with the checkout's root written as ``<repo>``: the generated
    manifest names the fleet file by absolute path, which differs between checkouts of the
    same commit and changes no outcome."""
    from oal.program.f_corpus import REPO

    return sha256_bytes(manifest.replace(str(REPO), "<repo>").encode())


def manifest_for(family: str, cut: str, parent: int) -> str:
    from oal.program.f_corpus import generate_manifest, oal_binary

    return generate_manifest(oal_binary(), family_file(family), family, f"{cut}_{RETURN}", parent)


# ----------------------------------------------------------------------------
# The decision rule
# ----------------------------------------------------------------------------


def pick_best(cands: Sequence[int], means: Sequence[float], bad: Sequence[bool], r: int):
    """The candidate with the highest mean among the safe ones (no hard violation); a tie within
    1e-9 keeps the rule's choice ``r``, then the lowest index. ``None`` for an empty safe menu.
    The native planner's ``pick`` is the same rule (checked at every decision of a run)."""
    ok = [(int(c), float(m)) for c, m, v in zip(cands, means, bad, strict=True) if not v]
    if not ok:
        return None
    top = max(m for _, m in ok)
    best = [c for c, m in ok if m >= top - TOL]
    return int(r) if int(r) in best else min(best)


def cue_pick(tree: dict, b, i: int, cands: Sequence[int], r: int) -> int:
    """The local cue policy at one row: the candidate with the largest strictly positive
    predicted gain over the rule's choice, the lowest index on ties, otherwise the rule."""
    others = [int(c) for c in cands if int(c) != int(r) and int(c) >= 0]
    if not others:
        return int(r)
    pred = predict_tree(tree, np.stack([features(b, i, c, r) for c in others]))
    top = float(pred.max())
    if not top > 0.0:
        return int(r)
    return min(c for c, p in zip(others, pred, strict=True) if p == top)


# ----------------------------------------------------------------------------
# One scored episode
# ----------------------------------------------------------------------------


def screen_episode(
    manifest: str,
    parent: int,
    rule: str,
    policy: str,
    tree: dict | None = None,
    log: list | None = None,
    workers: int = 1,
) -> dict:
    """One whole episode of ``policy`` on the realized future (salt 0) of ``parent``.

    The scored environment is never re-keyed: every fork the planner makes is a copy re-keyed
    with a salt of the block. ``tree`` is the cue model for a ``cue_*`` policy. ``log`` (a list)
    receives, for a depth-2 policy, ``(barrier, features, gain over the rule)`` of every safe
    candidate other than the rule's at every eligible decision. Returns the outcome, the counts
    of both planning levels and the applied choices of every barrier (for the replay check).
    """
    from oal.env import outcome_rows
    from oal.program.f_corpus import factory_for

    kind, block, depth = parse_policy(policy)
    if kind == "cue" and tree is None:
        raise ValueError(f"{policy} needs a fitted cue tree")
    salts = list(BLOCKS[block]) if kind == "search" else []
    elig = eligible_assets(manifest)
    eset = set(elig)
    env = factory_for(manifest, rule, workers)(1)
    b = env.reset(np.array([parent], np.uint64))
    choices: list[np.ndarray] = []
    c = {
        "focal_decisions": 0,
        "changed": 0,
        "outer_unsafe_excluded": 0,
        "outer_empty_safe": 0,
        "outer_hard_violation_forks": 0,
        "rule_abstained": 0,
        "continuations": 0,
        "rule_rollouts": 0,
        "reused": 0,
        "shadowed": 0,
        "inner_decisions": 0,
        "inner_changed": 0,
        "inner_unsafe": 0,
        "inner_empty_safe": 0,
        "hard_violation_forks": 0,
    }
    reseeds: dict[int, int] = {}
    last_plan: dict | None = None
    barrier = 0
    while len(b):
        ch = np.asarray(env.rule_choices(rule), np.int16).copy()
        if kind != "rstar":
            fixed: list[tuple[int, int]] = []
            for i in range(len(b)):
                if int(b.keys[i, 1]) not in eset or int(b.valid[i].sum()) < 2:
                    continue
                r = int(ch[i])
                c["focal_decisions"] += 1
                c["rule_abstained"] += int(r < 0)
                if kind == "search":
                    p = env.plan_row(0, i, fixed, rule, salts, elig, depth)
                    if int(p["rule"]) != r:
                        raise RuntimeError("the planner's rule choice differs from the rule's")
                    cands = [int(x) for x in p["candidates"]]
                    mine = pick_best(cands, p["means"], p["unsafe"], r)
                    if (mine is None) != bool(p["empty_safe"]) or (
                        mine is not None and mine != int(p["pick"])
                    ):
                        raise RuntimeError("the native pick differs from the decision rule")
                    pick = int(p["pick"])
                    last_plan = {
                        "barrier": barrier,
                        "row": i,
                        "fixed": list(fixed),
                        "digests": p["digests"],
                        "shares": p["shares"],
                        "pick": pick,
                    }
                    c["outer_unsafe_excluded"] += int(sum(p["unsafe"]))
                    c["outer_empty_safe"] += int(bool(p["empty_safe"]))
                    c["outer_hard_violation_forks"] += int(sum(sum(h) for h in p["hard"]))
                    st = p["stats"]
                    for k in (
                        "continuations",
                        "rule_rollouts",
                        "reused",
                        "shadowed",
                        "inner_decisions",
                        "inner_changed",
                        "inner_unsafe",
                        "inner_empty_safe",
                        "hard_violation_forks",
                    ):
                        c[k] += int(st[k])
                    for s, n in st["reseeds"]:
                        reseeds[int(s)] = reseeds.get(int(s), 0) + int(n)
                    if (
                        log is not None
                        and depth == 2
                        and r in cands
                        and not p["unsafe"][cands.index(r)]
                    ):
                        base = p["means"][cands.index(r)]
                        for cand, m, bad in zip(cands, p["means"], p["unsafe"], strict=True):
                            if cand != r and cand >= 0 and not bad:
                                log.append((barrier, features(b, i, cand, r), m - base))
                else:
                    cands = [int(x) for x in np.flatnonzero(b.valid[i])]
                    pick = cue_pick(tree, b, i, cands, r)
                c["changed"] += int(pick != r)
                ch[i] = pick
                fixed.append((i, pick))
        choices.append(ch.copy())
        b = env.step(ch)
        barrier += 1
    (out,) = outcome_rows(env.outcomes())
    return {
        "split_share": float(out["split_share"]),
        "hard_violations": int(out["hard_violations"]),
        "digest": str(out["digest"]),
        "barriers": barrier,
        **c,
        "salts_used": sorted(reseeds),
        "reseeds": {str(k): v for k, v in sorted(reseeds.items())},
        "choices": choices,
        "last_plan": last_plan,
    }


def replan_last(manifest: str, parent: int, rule: str, policy: str, res: dict) -> bool:
    """The inner-level replay check of a planned episode: replays its choices up to its last
    planned decision and plans that decision again, with and without salt-agreement reuse; both
    must give exactly the recorded values (every continuation's share and digest) and pick."""
    from oal.program.f_corpus import factory_for

    last = res.get("last_plan")
    if last is None:
        return True
    _, block, depth = parse_policy(policy)
    env = factory_for(manifest, rule, 1)(1)
    b = env.reset(np.array([parent], np.uint64))
    for ch in res["choices"][: last["barrier"]]:
        b = env.step(np.asarray(ch, np.int16))
    if len(b) != len(res["choices"][last["barrier"]]):
        return False
    elig = eligible_assets(manifest)
    for reuse in (True, False):
        p = env.plan_row(
            0, last["row"], last["fixed"], rule, list(BLOCKS[block]), elig, depth, reuse
        )
        if (p["digests"], p["shares"], int(p["pick"])) != (
            last["digests"],
            last["shares"],
            last["pick"],
        ):
            return False
    return True


def replay(manifest: str, parent: int, rule: str, choices: Sequence[np.ndarray]) -> dict:
    """The episode with ``choices`` applied barrier by barrier and nothing planned: it must end
    exactly where the planned episode did."""
    from oal.env import outcome_rows
    from oal.program.f_corpus import factory_for

    env = factory_for(manifest, rule, 1)(1)
    b = env.reset(np.array([parent], np.uint64))
    for ch in choices:
        if len(b) != len(ch):
            raise RuntimeError("the replay's barrier differs from the recorded one")
        b = env.step(np.asarray(ch, np.int16))
    if len(b):
        raise RuntimeError("the replay did not end with the recorded choices")
    (out,) = outcome_rows(env.outcomes())
    return {"split_share": float(out["split_share"]), "digest": str(out["digest"])}


# ----------------------------------------------------------------------------
# Tasks and files
# ----------------------------------------------------------------------------


def task_key(parent: int, family: str, cut: str, policy: str) -> str:
    return f"{parent}/{family}/{cut}/{policy}"


def traj_path(out: Path, policy: str, family: str, cut: str, parent: int) -> Path:
    return out / "trajectories" / policy / f"{family}-{cut}-{parent}.npz"


def write_npz(path: Path, **arrays) -> None:
    """Written whole or not at all: a temporary file of this process, then a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    """``path`` holds either its old content or all of ``text``, whenever the run is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def repair_rows(rows_path: Path) -> int:
    """Drops a torn last line (a run killed while appending it) so a resume reruns that task;
    returns the bytes dropped. Every complete line must be a row: anything else is refused."""
    if not rows_path.exists():
        return 0
    data = rows_path.read_bytes()
    keep = data.rfind(b"\n") + 1
    for line in data[:keep].splitlines():
        if line.strip():
            try:
                json.loads(line)
            except ValueError as e:
                raise SystemExit(f"{rows_path} holds a damaged complete line: {e}") from e
    if keep < len(data):
        with rows_path.open("r+b") as fh:
            fh.truncate(keep)
            fh.flush()
            os.fsync(fh.fileno())
    return len(data) - keep


def lock_out(out: Path):
    """An exclusive lock on the output directory for the life of a run, so that two runners
    never append the same task twice. The kernel releases it when the process dies."""
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    fh = (out / ".lock").open("w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise SystemExit(f"another runner holds {out}; one runner per output directory") from None
    return fh


def _worker_init(runner: int) -> None:
    """A worker never outlives its runner (pid ``runner``): on Linux it is killed when the
    runner dies, so a killed run leaves no orphan finishing a task behind a resume."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    if sys.platform.startswith("linux"):
        import ctypes
        import signal

        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        except (OSError, AttributeError):
            pass
        if os.getppid() != runner:  # the runner died before the signal was armed
            os._exit(1)


def peak_rss_mib() -> int:
    """This process's peak resident memory, MiB (resource accounting, not an outcome)."""
    import resource

    kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kib / (1024 * 1024 if sys.platform == "darwin" else 1024))


def run_task(task: dict) -> dict:
    """One (parent, cell, policy) of the matrix: the episode, its replay check, its trajectory
    file (choices and, for depth 2, the candidate log) and its row."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    parent, family, cut, policy = task["parent"], task["family"], task["cut"], task["policy"]
    check_parent(parent, task["screen"])
    kind, block, depth = parse_policy(policy)
    t0, c0 = time.perf_counter(), time.process_time()
    manifest = manifest_for(family, cut, parent)
    log: list | None = [] if (kind == "search" and depth == 2) else None
    tree = None
    if kind == "cue":
        tree = cue_model_for(task["cue"], parent)
    res = screen_episode(manifest, parent, task["rule"], policy, tree=tree, log=log)
    seconds, cpu = time.perf_counter() - t0, time.process_time() - c0
    rep = replay(manifest, parent, task["rule"], res["choices"])
    inner_ok = replan_last(manifest, parent, task["rule"], policy, res)
    task_cpu = time.process_time() - c0
    flat = np.concatenate(res["choices"]) if res["choices"] else np.zeros(0, np.int16)
    offsets = np.cumsum([0] + [len(x) for x in res["choices"]]).astype(np.int64)
    arrays = {"choices": flat.astype(np.int16), "offsets": offsets}
    if log is not None:
        n = len(log)
        arrays["barrier"] = np.array([x[0] for x in log], np.int64)
        arrays["x"] = (
            np.stack([x[1] for x in log]).astype(np.float64) if n else np.zeros((0, 0), np.float64)
        )
        arrays["gain"] = np.array([x[2] for x in log], np.float64)
    path = traj_path(Path(task["out"]), policy, family, cut, parent)
    write_npz(path, **arrays)
    row = {
        "schema": SCHEMA,
        "evidence": LABEL,
        "screen": task["screen"],
        "parent": parent,
        "family": family,
        "cut": cut,
        "regime": f"{cut}_{RETURN}",
        "policy": policy,
        "block": block,
        "salts": list(BLOCKS[block]) if block else [],
        "depth": depth,
        "rule": task["rule"],
        "plan_sha256": task["plan_sha256"],
        "manifest_sha256": manifest_sha256(manifest),
        "choices_sha256": sha256_bytes(flat.astype("<i2").tobytes() + offsets.tobytes()),
        "replay_ok": rep["digest"] == res["digest"] and rep["split_share"] == res["split_share"],
        "inner_replay_ok": inner_ok,
        "candidate_rows": None if log is None else len(log),
        "seconds": seconds,
        "cpu_seconds": cpu,
        "task_cpu_seconds": task_cpu,
        "worker_peak_rss_mib": peak_rss_mib(),
    }
    row |= {k: v for k, v in res.items() if k not in ("choices", "last_plan")}
    if kind == "cue":
        row["cue_fit_on_half"] = task["cue"]["fit_on_half_for"][str(parent)]
    return row


def read_keys(rows_path: Path) -> set[str]:
    """The (parent, cell, policy) keys already written, read without any outcome field. A key
    written twice is refused: a resume never duplicates a row, so a duplicate means damage."""
    if not rows_path.exists():
        return set()
    keys: set[str] = set()
    for line in rows_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            k = task_key(r["parent"], r["family"], r["cut"], r["policy"])
            if k in keys:
                raise SystemExit(f"{rows_path} holds {k} twice")
            keys.add(k)
    return keys


def load_rows(rows_path: Path) -> list[dict]:
    return [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def make_plan(screen: str, parents: Sequence[int], cells: Sequence, policies: Sequence[str]):
    rule, _ = frozen_rule()
    for p in parents:
        check_parent(p, screen)
    if screen == "development" and (
        tuple(parents) != SCREEN_PARENTS or tuple(cells) != CELLS or tuple(policies) != POLICIES
    ):
        raise ValueError("the development screen runs exactly the fixed matrix")
    return {
        "schema": SCHEMA,
        "evidence": LABEL,
        "screen": screen,
        "protocol_note": "outside the registered analyses of OAL-CPU-01 (deviation entry 104)",
        "parents": list(parents),
        "cells": [list(c) for c in cells],
        "return": RETURN,
        "policies": list(policies),
        "blocks": {k: list(v) for k, v in BLOCKS.items()},
        "rule": rule,
        "roles": list(ROLES),
        "tie": TOL,
        "cue_tree": CUE_TREE,
        "split_seed": SPLIT_SEED,
        "bootstrap": BOOTSTRAP,
        "pass_gain_pp": PASS_GAIN_PP,
        "build": build_identity(),
    }


def bind_plan(out: Path, plan: dict) -> str:
    """Writes the plan on the first run; on a resume refuses any other plan or build."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != plan:
            diff = sorted(k for k in set(old) | set(plan) if old.get(k) != plan.get(k))
            raise SystemExit(
                f"{path} holds another plan or build (differs in {diff}); "
                "a matrix is never resumed across builds or plans"
            )
    else:
        write_text_atomic(path, json.dumps(plan, indent=1, sort_keys=True) + "\n")
    return sha256_bytes(canonical(plan))


# ----------------------------------------------------------------------------
# The local cue model (step 4)
# ----------------------------------------------------------------------------


def fit_cues(out: Path, plan: dict, block: str) -> dict:
    """One tree per held-out half for ``block``: fitted on the depth-2 candidate gains of the
    other half's parents (all nine cells), never on the parent it is replayed on."""
    parents = sorted(plan["parents"])
    half = dict(zip(parents, halves(len(parents), SPLIT_SEED).tolist(), strict=True))
    folds = []
    for h in (0, 1):
        train = [p for p in parents if half[p] == h]
        xs, ys = [], []
        for p in train:
            for f, c in plan["cells"]:
                z = np.load(traj_path(out, f"d2_{block}", f, c, p))
                if len(z["gain"]):
                    xs.append(z["x"])
                    ys.append(z["gain"])
        x = np.concatenate(xs) if xs else np.zeros((0, 0))
        y = np.concatenate(ys) if ys else np.zeros(0)
        tree = fit_tree(x, y, **CUE_TREE) if len(y) else {"value": 0.0, "n": 0}
        folds.append(
            {
                "fit_on_half": h,
                "train_parents": train,
                "replay_parents": [p for p in parents if half[p] != h],
                "candidate_rows": len(y),
                "tree": tree,
            }
        )
    return {
        "evidence": LABEL,
        "block": block,
        "split_seed": SPLIT_SEED,
        "tree_params": CUE_TREE,
        "features": "candidate columns, candidate minus the rule's candidate, self_job",
        "fit_on_half_for": {str(p): 1 - half[p] for p in parents},
        "folds": folds,
    }


def cue_model_for(cue: dict, parent: int) -> dict:
    """The tree replayed on ``parent``: the one fitted on the half it does not belong to."""
    h = cue["fit_on_half_for"][str(parent)]
    fold = cue["folds"][h]
    if parent in fold["train_parents"] or parent not in fold["replay_parents"]:
        raise ValueError(f"the cue tree for parent {parent} was fitted on that parent")
    return fold["tree"]


def bind_cue(out: Path, plan: dict, block: str) -> dict:
    """Fits the block's cue trees, or on a resume refits and checks they are unchanged."""
    cue = fit_cues(out, plan, block)
    path = out / "cue" / f"{block}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cue, indent=1, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} differs from a refit on the same rows")
    else:
        write_text_atomic(path, text)
    return cue


# ----------------------------------------------------------------------------
# Running a matrix
# ----------------------------------------------------------------------------


def expected_cpu(family: str, cut: str, policy: str) -> float:
    """The measured mean CPU seconds of a task of this kind (``TASK_CPU_HINT``); R* and the
    cue replays (depth 0) cost well under a second."""
    _, _, depth = parse_policy(policy)
    return TASK_CPU_HINT.get((cut, depth), {}).get(family, 0.0)


def _cost_rank(t: dict) -> tuple:
    """Longest first: the expected cost of the task's kind, then a fixed order."""
    exp = expected_cpu(t["family"], t["cut"], t["policy"])
    return (-exp, -int(t["cut"][1:]), t["parent"], t["family"], t["policy"])


def run_matrix(out: Path, plan: dict, workers: int, progress=None) -> bool:
    """Runs every missing (parent, cell, policy) of ``plan``; returns whether it is complete.

    Safe to kill at any point and rerun with the same arguments: a row is appended (and
    fsynced) only after its task finished and wrote its trajectory, a torn last line is
    dropped on resume, the plan and cue files are replaced atomically, workers die with the
    runner and one runner holds the directory. A rerun skips every key written, so nothing is
    lost or written twice. Tasks start longest first. Prints counts, elapsed minutes and the
    peak worker memory only, never an outcome."""
    progress = progress or sys.stderr
    lock = lock_out(out)
    try:
        return _run_matrix(out, plan, workers, progress)
    finally:
        lock.close()


def _run_matrix(out: Path, plan: dict, workers: int, progress) -> bool:
    t0 = time.monotonic()
    plan_sha = bind_plan(out, plan)
    rows_path = out / "rows.jsonl"
    torn = repair_rows(rows_path)
    if torn:
        print(f"[{LABEL}] dropped a torn last line ({torn} bytes); its task reruns", file=progress)
    done = read_keys(rows_path)
    base = {
        "screen": plan["screen"],
        "rule": plan["rule"],
        "plan_sha256": plan_sha,
        "out": str(out),
    }
    cells = [tuple(c) for c in plan["cells"]]

    def todo(policies: Iterable[str], extra: Mapping | None = None) -> list[dict]:
        ts = [
            base | {"parent": p, "family": f, "cut": c, "policy": pol} | dict(extra or {})
            for p in plan["parents"]
            for f, c in cells
            for pol in policies
            if task_key(p, f, c, pol) not in done
        ]
        return sorted(ts, key=_cost_rank)

    def execute(tasks: list[dict], phase: str) -> None:
        print(f"[{LABEL}] {phase}: {len(tasks)} to run, {len(done)} rows written", file=progress)
        if not tasks:
            return
        # Spawned workers: the parent may hold native threads, and fork() under threads can
        # deadlock a child hours into a run. Tasks are submitted longest first and a pool
        # starts them in submission order.
        ctx = mp.get_context("spawn")
        rss = 0
        with (
            ProcessPoolExecutor(
                workers, mp_context=ctx, initializer=_worker_init, initargs=(os.getpid(),)
            ) as pool,
            rows_path.open("a") as fh,
        ):
            futs = [pool.submit(run_task, t) for t in tasks]
            for n, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                done.add(task_key(row["parent"], row["family"], row["cut"], row["policy"]))
                rss = max(rss, int(row["worker_peak_rss_mib"]))
                if n % 10 == 0 or n == len(tasks):
                    mins = int((time.monotonic() - t0) // 60)
                    print(
                        f"  {phase}: {n}/{len(tasks)} done, {mins} min elapsed, "
                        f"peak worker memory {rss} MiB",
                        file=progress,
                    )

    search = [p for p in plan["policies"] if parse_policy(p)[0] != "cue"]
    execute(todo(search), "search")
    for policy in [p for p in plan["policies"] if parse_policy(p)[0] == "cue"]:
        block = parse_policy(policy)[1]
        need = [task_key(p, f, c, f"d2_{block}") for p in plan["parents"] for f, c in cells]
        if any(k not in done for k in need):
            print(f"  {policy}: waits for every d2_{block} row", file=progress)
            continue
        cue = bind_cue(out, plan, block)
        execute(todo([policy], {"cue": cue}), policy)
    total = len(plan["parents"]) * len(cells) * len(plan["policies"])
    return len(done) >= total and all(
        task_key(p, f, c, pol) in done
        for p in plan["parents"]
        for f, c in cells
        for pol in plan["policies"]
    )


# ----------------------------------------------------------------------------
# The analysis (step 5)
# ----------------------------------------------------------------------------


def _interval(values: np.ndarray, baseline: np.ndarray) -> dict:
    from oal.stats import paired_difference

    d = paired_difference(
        values,
        baseline,
        scale=100.0,
        n_resamples=BOOTSTRAP["resamples"],
        seed=BOOTSTRAP["seed"],
        confidence=BOOTSTRAP["confidence"],
    )
    return {"estimate": d.estimate, "lower": d.lower, "upper": d.upper, "n": d.n}


def check_matrix(rows: list[dict], plan: dict) -> dict[tuple, dict]:
    """The complete matrix of one plan and build, by (parent, family, cut, policy), or refuse."""
    if plan.get("screen") != "development":
        raise SystemExit("only the development screen has an analysis; trial rows have none")
    if tuple(plan["parents"]) != SCREEN_PARENTS:
        raise SystemExit("the plan's parents are not the screen's 10000-10029")
    if tuple(tuple(c) for c in plan["cells"]) != CELLS or tuple(plan["policies"]) != POLICIES:
        raise SystemExit("the plan is not the fixed matrix of nine cells and seven policies")
    plan_sha = sha256_bytes(canonical(plan))
    by: dict[tuple, dict] = {}
    for r in rows:
        check_screen_parent(r["parent"])
        if r.get("screen") != "development" or r.get("plan_sha256") != plan_sha:
            raise SystemExit(
                f"a row of another plan or build: {task_key(r['parent'], r['family'], r['cut'], r['policy'])}"
            )
        if r.get("evidence") != LABEL:
            raise SystemExit("a row without the simulated, development, exploratory label")
        k = (r["parent"], r["family"], r["cut"], r["policy"])
        if k in by:
            raise SystemExit(f"duplicate row {k}")
        by[k] = r
    want = [
        (p, f, c, pol)
        for p in plan["parents"]
        for f, c in plan["cells"]
        for pol in plan["policies"]
    ]
    missing = [k for k in want if k not in by]
    extra = sorted(set(by) - set(want))
    if missing or extra:
        raise SystemExit(
            f"incomplete matrix: {len(by)} rows, {len(missing)} missing, {len(extra)} unexpected; "
            "no analysis of an incomplete matrix"
        )
    return by


def analyse(rows: list[dict], plan: dict, rstar_record: Mapping | None = None) -> dict:
    """Both blocks, the local replays, depth increments and every failure, from the complete
    matrix only. Per parent the endpoint is 100 x the equal-weight mean over the nine cells of
    (policy - R*) split share; intervals are paired 95% percentile intervals over whole parents
    (50,000 resamples, PCG64 seed 20261214)."""
    by = check_matrix(rows, plan)
    parents = list(plan["parents"])
    cells = [tuple(c) for c in plan["cells"]]

    def level(policy: str) -> np.ndarray:
        return np.array(
            [np.mean([by[(p, f, c, policy)]["split_share"] for f, c in cells]) for p in parents]
        )

    rstar = level("rstar")
    failures: list[str] = []
    scored_hard = {
        pol: int(sum(by[(p, f, c, pol)]["hard_violations"] for p in parents for f, c in cells))
        for pol in plan["policies"]
    }
    for pol, n in scored_hard.items():
        if n:
            failures.append(f"{n} hard violations in scored {pol} trajectories")
    replay_bad = [k for k, r in by.items() if not (r.get("replay_ok") and r.get("inner_replay_ok"))]
    if replay_bad:
        failures.append(
            f"{len(replay_bad)} trajectories did not replay to the same digest or values"
        )
    report: dict = {
        "evidence": LABEL,
        "schema": SCHEMA,
        "status": "development screen, exploratory; outside the registered analyses",
        "parents": parents,
        "cells": [f"{f}/{c}" for f, c in cells],
        "bootstrap": BOOTSTRAP,
        "rule": plan["rule"],
        "rstar_mean_split_share": float(rstar.mean()),
        "scored_hard_violations": scored_hard,
        "replay_failures": len(replay_bad),
        "blocks": {},
    }
    if rstar_record is not None:
        frozen = {c["spec"]: c["mean_split_share"] for c in rstar_record.get("contenders", [])}
        want = frozen.get(plan["rule"])
        report["rstar_reconciliation"] = {
            "frozen_development_sweep_mean": want,
            "this_matrix_mean": float(rstar.mean()),
            "equal": want is not None and abs(float(rstar.mean()) - want) <= 1e-12,
        }
        if not report["rstar_reconciliation"]["equal"]:
            failures.append(
                "R*'s level differs from the frozen development sweep: gains are not interpreted"
            )
    shared_failures = list(failures)
    for blk, salts in BLOCKS.items():
        d1, d2, cue = level(f"d1_{blk}"), level(f"d2_{blk}"), level(f"cue_{blk}")
        e: dict = {
            "salts": list(salts),
            "depth1_gain_pp": _interval(d1, rstar),
            "depth2_gain_pp": _interval(d2, rstar),
            "depth_increment_pp": _interval(d2, d1),
            "cue_replay_gain_pp": _interval(cue, rstar),
            "cue_interval_note": "approximate: the training folds overlap across predictions",
        }
        bfail: list[str] = []
        for pol in (f"d1_{blk}", f"d2_{blk}"):
            rs = [by[(p, f, c, pol)] for p in parents for f, c in cells]
            acc = {
                k: int(sum(r[k] for r in rs))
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
                )
            }
            used = sorted({s for r in rs for s in r["salts_used"]})
            acc["salts_used"] = used
            e[pol] = acc
            if not set(used) <= set(salts) or 0 in used:
                bfail.append(f"{pol} planned with salts {used}, outside its block {list(salts)}")
            empty = acc["outer_empty_safe"] + acc["inner_empty_safe"]
            if empty:
                bfail.append(f"{pol}: {empty} empty safe menus (a failed screen)")
        cue_rows = [by[(p, f, c, f"cue_{blk}")] for p in parents for f, c in cells]
        e[f"cue_{blk}"] = {
            "focal_decisions": int(sum(r["focal_decisions"] for r in cue_rows)),
            "changed": int(sum(r["changed"] for r in cue_rows)),
            "salts_used": sorted({s for r in cue_rows for s in r["salts_used"]}),
        }
        if e[f"cue_{blk}"]["salts_used"]:
            bfail.append(f"cue_{blk} forked, which a local policy never does")
        g, cu = e["depth2_gain_pp"], e["cue_replay_gain_pp"]
        e["oracle_bar"] = g["estimate"] >= PASS_GAIN_PP and g["lower"] > 0
        e["local_bar"] = cu["lower"] > 0
        if not e["oracle_bar"]:
            bfail.append(
                f"block {blk}: depth-2 gain below the bar (>= {PASS_GAIN_PP} with lower bound > 0)"
            )
        if not e["local_bar"]:
            bfail.append(f"block {blk}: local replay gain lower bound not above 0")
        e["failures"] = bfail
        e["pass"] = not bfail and not shared_failures
        report["blocks"][blk] = e
        failures.extend(bfail)
    desc: dict = {}
    for f, c in cells:
        for blk in BLOCKS:
            for pol in (f"d2_{blk}", f"cue_{blk}"):
                v = np.array([by[(p, f, c, pol)]["split_share"] for p in parents])
                base = np.array([by[(p, f, c, "rstar")]["split_share"] for p in parents])
                desc.setdefault(f"{f}/{c}", {})[pol] = _interval(v, base)
    report["cells_descriptive"] = desc
    report["cells_note"] = "descriptive only: no slice can rescue a failed screen"
    report["failures"] = failures
    report["pass"] = all(e["pass"] for e in report["blocks"].values()) and not failures
    report["verdict"] = (
        "pass: both salt blocks show >= 5 points of depth-2 development oracle gain with lower "
        "bound > 0 and a local replay gain with lower bound > 0. This justifies considering a "
        "separately registered rental only; it is no five-point claim for any learner."
        if report["pass"]
        else "fail: stop, no rental recommendation."
    )
    return report


# ----------------------------------------------------------------------------
# The cost estimate (integration parents only)
# ----------------------------------------------------------------------------


def lpt_wall(durations: Sequence[float], threads: int) -> float:
    """Wall time of longest-first list scheduling of ``durations`` on ``threads``."""
    loads = [0.0] * threads
    for d in sorted(durations, reverse=True):
        i = min(range(threads), key=loads.__getitem__)
        loads[i] += d
    return max(loads) if loads else 0.0


def project_cost(rows: list[dict], threads: Sequence[int] = (8, 12, 16, 22)) -> dict:
    """Projects the fixed matrix (30 parents x 9 cells x 7 policies) from trial rows: each
    (cell, policy) task of the matrix takes the CPU time of a trial parent's same task (the
    episode and its replay checks), cycling through the measured parents; cue replays are
    costed as their trial rows or, without them, as R*'s. One task runs on one thread. Rows
    may come from several trial runs; a (parent, cell, policy) measured twice counts once (the
    first row). A search task a measured parent lacks while the other block's task of the same
    parent, cell and depth was measured takes that block's time (listed in ``substituted``):
    the two blocks do the same work on other salts."""
    for r in rows:
        check_trial_parent(r["parent"])
    first: dict[str, dict] = {}
    for r in rows:
        first.setdefault(task_key(r["parent"], r["family"], r["cut"], r["policy"]), r)
    cpu_of = {
        (r["parent"], r["family"], r["cut"], r["policy"]): float(
            r["task_cpu_seconds"] if "task_cpu_seconds" in r else r["cpu_seconds"]
        )
        for r in first.values()
    }
    substituted = []
    for parent in sorted({k[0] for k in cpu_of}):
        for f, c in CELLS:
            for pol in SEARCH:
                kind, blk, depth = parse_policy(pol)
                if kind != "search" or (parent, f, c, pol) in cpu_of:
                    continue
                other = f"d{depth}_{'B' if blk == 'A' else 'A'}"
                if (parent, f, c, other) in cpu_of:
                    cpu_of[(parent, f, c, pol)] = cpu_of[(parent, f, c, other)]
                    substituted.append(f"{task_key(parent, f, c, pol)} <- {other}")
    meas: dict[tuple, list[float]] = {}
    for (_parent, f, c, pol), cpu in sorted(cpu_of.items()):
        meas.setdefault((f, c, pol), []).append(cpu)
    tasks, by_cut, missing = [], {}, []
    for f, c in CELLS:
        for pol in POLICIES:
            m = meas.get((f, c, pol)) or (meas.get((f, c, "rstar")) if pol in CUE else None)
            if not m:
                missing.append(f"{f}/{c}/{pol}")
                continue
            for i in range(len(SCREEN_PARENTS)):
                d = m[i % len(m)]
                tasks.append(d)
                by_cut.setdefault(c, {}).setdefault(pol, 0.0)
                by_cut[c][pol] += d
    total = float(sum(tasks))
    return {
        "evidence": "simulated, development, exploratory: cost measured on integration parents",
        "measured_parents": sorted({r["parent"] for r in rows}),
        "measured_tasks": len(first),
        "substituted": substituted,
        "missing": missing,
        "per_cut_policy_cpu_hours": {
            c: {p: v / 3600 for p, v in pols.items()} for c, pols in sorted(by_cut.items())
        },
        "per_task_mean_cpu_seconds": {
            f"{f}/{c}/{p}": float(np.mean(v)) for (f, c, p), v in sorted(meas.items())
        },
        "per_task_max_cpu_seconds": {
            f"{f}/{c}/{p}": float(np.max(v)) for (f, c, p), v in sorted(meas.items())
        },
        "total_cpu_hours": total / 3600,
        "longest_task_hours": max(tasks) / 3600 if tasks else 0.0,
        "wall_hours": {str(t): lpt_wall(tasks, t) / 3600 for t in threads},
    }


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------


def cmd_run(args) -> int:
    rule, rec = frozen_rule()
    if rule != EXPECTED_RULE:
        raise SystemExit(f"the frozen R* is {rule!r}, not the {EXPECTED_RULE!r} this screen fixes")
    out = Path(args.out)
    plan = make_plan("development", SCREEN_PARENTS, CELLS, POLICIES)
    if run_matrix(out, plan, args.workers):
        rep = analyse(load_rows(out / "rows.jsonl"), plan, rec)
        write_text_atomic(out / "analysis.json", json.dumps(rep, indent=1) + "\n")
        print(f"[{LABEL}] matrix complete; analysis written to {out / 'analysis.json'}")
    else:
        print(f"[{LABEL}] matrix incomplete; rerun the same command to resume", file=sys.stderr)
    return 0


def cmd_analyse(args) -> int:
    out = Path(args.out)
    plan = json.loads((out / "plan.json").read_text())
    _, rec = frozen_rule()
    rep = analyse(load_rows(out / "rows.jsonl"), plan, rec)
    write_text_atomic(out / "analysis.json", json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


def _parents(spec: str) -> list[int]:
    if ":" in spec:
        lo, hi = (int(x) for x in spec.split(":"))
        return list(range(lo, hi))
    return [int(x) for x in spec.split(",") if x]


def cmd_trial(args) -> int:
    parents = _parents(args.parents)
    cells = [tuple(c.split("/")) for c in args.cells.split(",")] if args.cells else list(CELLS)
    policies = args.policies.split(",") if args.policies else list(POLICIES)
    for p in policies:
        parse_policy(p)
    plan = make_plan("trial", parents, cells, policies)
    run_matrix(Path(args.out), plan, args.workers)
    return 0


def cmd_cost(args) -> int:
    rows = [r for path in args.rows for r in load_rows(Path(path))]
    threads = [int(t) for t in args.threads.split(",")]
    print(json.dumps(project_cost(rows, threads), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the fixed matrix on split_dev 10000-10029, once")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=16)
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("analyse", help="the analysis of a complete matrix")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_analyse)
    t = sub.add_parser("trial", help="the same code on integration parents 1000-1999")
    t.add_argument("--parents", required=True, help="a list a,b,c or a half-open range lo:hi")
    t.add_argument("--cells", default=None, help="family/cut,... (default: all nine)")
    t.add_argument("--policies", default=None, help=f"subset of {','.join(POLICIES)}")
    t.add_argument("--out", required=True)
    t.add_argument("--workers", type=int, default=6)
    t.set_defaults(fn=cmd_trial)
    c = sub.add_parser("cost", help="project the matrix's cost from trial rows")
    c.add_argument("--rows", required=True, nargs="+", help="rows.jsonl of one or more trials")
    c.add_argument("--threads", default="8,12,16,22")
    c.set_defaults(fn=cmd_cost)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
