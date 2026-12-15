"""Whole-episode placement oracle by rollout (exploratory, outside OAL-CPU-01).

At every focal decision (an island node with role D, E or F and at least two feasible actions,
the eligibility of Experiment F) the oracle forks each candidate action from a snapshot, lets
the tuned rule R* decide everything else to the end of the episode, and takes the candidate
with the highest mean split share; a tie keeps R*'s own action. The episode then continues
from the chosen action, so the measured quantity is the realized split share of a whole
episode, compared with R* alone on the same parent.

Three selection modes differ only in which hidden futures the forks see:

- ``clair``: salt 0, the realized future itself. A hindsight upper bound: where the future is
  random the choice has seen the noise it is scored on.
- ``blockA`` (salts 1, 2) and ``blockB`` (salts 3, 4): the forks see re-keyed futures and the
  episode is scored on the realized one, which no fork saw. Their mean is the bound with the
  winner's curse removed, and their agreement is the salt-block check.

A fourth mode, ``nested``, values each candidate by the one-step oracle's own continuation
(two levels of lookahead, hindsight); it is affordable only on the 2-minute episodes.

``python -m oal.explore.rollout run`` writes one JSON line per (parent, family, regime, mode)
and, with ``--decisions``, the visible observation of every focal decision with the fork means
(the training data of the visible-cue model). ``cue`` fits that model on half the parents and
replays it closed-loop on the other half.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from oal.explore import LABEL
from oal.explore.bounds import fit_tree, halves, interval, predict_tree

ROLES = ("D", "E", "F")
TOL = 1e-9
MODES = {"clair": (0,), "blockA": (1, 2), "blockB": (3, 4)}
FAMILIES = ("prereg_a1", "prereg_a2", "prereg_a3")
CUTS = ("c02", "c10", "c30")
RETURNS = ("ample", "scarce", "impossible", "uncut")
DEV_RANGES = {"split_dev": (10000, 10030), "integration": (1000, 2000)}


def check_dev_seed(seed: int) -> None:
    """Refuse any parent outside the development namespaces of the seed registry."""
    if not any(lo <= seed < hi for lo, hi in DEV_RANGES.values()):
        raise ValueError(f"parent {seed} is not a development parent: {DEV_RANGES}")


def family_file(family: str) -> str:
    from oal.program.f_corpus import REPO

    return str(REPO / "scenarios" / "families" / "prereg-a" / f"{family.replace('_', '-')}.toml")


class Forker:
    """Continuations of one snapshot under R*, one slot per (candidate, salt)."""

    def __init__(self, manifest: str, rule: str):
        from oal.program.f_corpus import factory_for

        self.factory = factory_for(manifest, rule, 1)
        self.rule = rule
        self.envs: dict[int, object] = {}
        self.continuations = 0

    def shares(self, blob: bytes, plan: list, fixed: dict, focal: tuple) -> list:
        """``plan`` is [(candidate, salt)]; ``fixed`` maps (node, seq) of rows of the same
        barrier that are already decided to their choice. Returns [(split share, hard
        violations, digest)] per plan entry."""
        from oal.env import DecisionBatch, outcome_rows

        n = len(plan)
        env = self.envs.get(n)
        if env is None:
            env = self.envs[n] = self.factory(n)
        for j, (_c, s) in enumerate(plan):
            env.restore(j, blob)
            env.reseed_future(j, int(s))
        b = DecisionBatch.coerce(env.observe())
        ch = np.asarray(env.rule_choices(self.rule), np.int16).copy()
        hit = 0
        for r in range(len(b)):
            key = (int(b.keys[r, 1]), int(b.keys[r, 2]))
            if key == focal:
                ch[r] = plan[int(b.keys[r, 0])][0]
                hit += 1
            elif key in fixed:
                ch[r] = fixed[key]
        if hit != n:
            raise RuntimeError("a restored fork does not expose the focal decision")
        b = env.step(ch)
        while len(b):
            b = env.step(np.asarray(env.rule_choices(self.rule), np.int16))
        outs = {int(o["episode"]): o for o in outcome_rows(env.outcomes())}
        self.continuations += n
        return [
            (float(outs[j]["split_share"]), int(outs[j]["hard_violations"]), str(outs[j]["digest"]))
            for j in range(n)
        ]


def pick_best(cands: list[int], means: list[float], bad: list[bool], r: int) -> int:
    """The candidate with the highest mean share among those without a hard violation; a tie
    within 1e-9 keeps the rule's action r, then the lowest menu index."""
    ok = [(c, m) for c, m, v in zip(cands, means, bad, strict=True) if not v]
    if not ok:
        return r
    top = max(m for _, m in ok)
    best = [c for c, m in ok if m >= top - TOL]
    return r if r in best else best[0]


def features(b, i: int, c: int, r: int) -> np.ndarray:
    """What the deciding node sees about candidate c next to the rule's choice r: the
    candidate's own columns, their difference from the rule's candidate, and the node's
    self_job block. All from the oal.obs/2 tensor row."""
    cc = np.asarray(b.candidates[i, c], dtype=float)
    cr = np.asarray(b.candidates[i, r], dtype=float) if r >= 0 else np.zeros_like(cc)
    return np.concatenate([cc, cc - cr, np.asarray(b.self_job[i], dtype=float)])


def feature_names(layout: dict) -> list[str]:
    cols = {x["name"]: [c["name"] for c in x.get("columns", [])] for x in layout["blocks"]}
    return (
        [f"cand.{n}" for n in cols["candidates"]]
        + [f"cand-rule.{n}" for n in cols["candidates"]]
        + [f"self.{n}" for n in cols["self_job"]]
    )


def episode(
    manifest: str,
    seed: int,
    rule: str,
    salts: tuple | None,
    model=None,
    log=None,
    start=None,
    nested: bool = False,
):
    """One whole episode. ``salts=None`` and ``model=None``: R* alone. ``salts``: the rollout
    oracle. ``model``: a fitted visible-cue tree and threshold, applied closed-loop. ``start``
    is (snapshot, {(node, seq): choice}): continue from the snapshot with those rows of its
    first barrier already decided. ``nested`` values each candidate by the rollout oracle's
    own continuation instead of R*'s (two levels of lookahead; only affordable on the shortest
    episodes). Returns the outcome row plus counts."""
    from oal.env import DecisionBatch, outcome_rows
    from oal.program.f_corpus import factory_for, role_assets

    asset_role = {a: r for r, a in role_assets(manifest).items()}
    env = factory_for(manifest, rule, 1)(1)
    forker = Forker(manifest, rule) if salts is not None else None
    forced: dict = {}
    if start is None:
        b = env.reset(np.array([seed], np.uint64))
    else:
        env.restore(0, start[0])
        forced = dict(start[1])
        b = DecisionBatch.coerce(env.observe())
    focal = changed = barrier = 0
    while len(b):
        ch = np.asarray(env.rule_choices(rule), np.int16).copy()
        idx = [
            i
            for i in range(len(b))
            if asset_role.get(int(b.keys[i, 1])) in ROLES and int(b.valid[i].sum()) >= 2
        ]
        if idx and (forker is not None or model is not None):
            blob = env.snapshot(0) if forker is not None else None
            fixed: dict = dict(forced)
            for i in idx:
                key = (int(b.keys[i, 1]), int(b.keys[i, 2]))
                if key in forced:
                    ch[i] = forced[key]
                    continue
                cands = [int(x) for x in np.flatnonzero(b.valid[i])]
                r = int(ch[i])
                focal += 1
                if nested:
                    means = [
                        episode(manifest, seed, rule, salts, start=(blob, fixed | {key: c}))[
                            "split_share"
                        ]
                        for c in cands
                    ]
                    pick = pick_best(cands, means, [False] * len(cands), r)
                elif forker is not None:
                    plan = [(c, s) for c in cands for s in salts]
                    res = forker.shares(blob, plan, fixed, key)
                    k = len(salts)
                    means = [
                        float(np.mean([x[0] for x in res[a * k : (a + 1) * k]]))
                        for a in range(len(cands))
                    ]
                    bad = [
                        any(x[1] > 0 for x in res[a * k : (a + 1) * k]) for a in range(len(cands))
                    ]
                    pick = pick_best(cands, means, bad, r)
                    if log is not None and r in cands:
                        base = means[cands.index(r)]
                        for c, m in zip(cands, means, strict=True):
                            if c != r:
                                log.append((barrier, features(b, i, c, r), m - base))
                else:
                    tree, threshold = model
                    others = [c for c in cands if c != r]
                    pick = r
                    if others and r in cands:
                        pred = predict_tree(tree, np.stack([features(b, i, c, r) for c in others]))
                        if pred.max() > threshold:
                            pick = others[int(pred.argmax())]
                fixed[key] = pick
                changed += int(pick != r)
                ch[i] = pick
        forced = {}
        b = env.step(ch)
        barrier += 1
    (out,) = outcome_rows(env.outcomes())
    return {
        "split_share": float(out["split_share"]),
        "hard_violations": int(out["hard_violations"]),
        "digest": str(out["digest"]),
        "focal_decisions": focal,
        "changed": changed,
        "barriers": barrier,
        "continuations": 0 if forker is None else forker.continuations,
    }


def run_task(task: dict) -> dict:
    """R* alone and the requested oracle modes on one (parent, family, regime)."""
    from oal.program.f_corpus import generate_manifest, oal_binary

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    seed, family, regime, rule = task["seed"], task["family"], task["regime"], task["rule"]
    check_dev_seed(seed)
    t0 = time.perf_counter()
    manifest = generate_manifest(oal_binary(), family_file(family), family, regime, seed)
    base = episode(manifest, seed, rule, None)
    row = {"seed": seed, "family": family, "regime": regime, "rule": rule, "evidence": LABEL}
    row["rstar"] = base
    feats, gains, barriers = [], [], []
    for mode in task["modes"]:
        log = [] if mode == task.get("log_mode") else None
        if mode == "nested":
            res = episode(manifest, seed, rule, MODES["clair"], nested=True)
        else:
            res = episode(manifest, seed, rule, MODES[mode], log=log)
        if log:
            barriers += [x[0] for x in log]
            feats += [x[1] for x in log]
            gains += [x[2] for x in log]
        row[mode] = res
    row["seconds"] = time.perf_counter() - t0
    if task.get("decisions_dir") and feats:
        np.savez_compressed(
            Path(task["decisions_dir"]) / f"{family}-{regime}-{seed}.npz",
            x=np.stack(feats).astype(np.float32),
            gain=np.array(gains),
            barrier=np.array(barriers),
        )
    return row


def rstar_spec() -> str:
    from oal.program.f_corpus import PROGRAM

    return json.loads((PROGRAM / "frozen" / "rstar.json").read_text())["rstar"]


def tasks_for(args) -> list[dict]:
    lo, hi = (int(x) for x in args.seeds.split(":"))
    regimes = [f"{c}_{r}" for c in args.cuts.split(",") for r in args.returns.split(",")]
    return [
        {
            "seed": s,
            "family": f,
            "regime": g,
            "rule": args.rule or rstar_spec(),
            "modes": args.modes.split(","),
            "log_mode": args.log_mode,
            "decisions_dir": args.decisions,
        }
        for s in range(lo, hi)
        for f in args.families.split(",")
        for g in regimes
    ]


def cmd_run(args) -> int:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.decisions:
        Path(args.decisions).mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["family"], r["regime"]))
    tasks = [t for t in tasks_for(args) if (t["seed"], t["family"], t["regime"]) not in done]
    # Longest episodes first, so the pool stays busy to the end.
    tasks.sort(key=lambda t: -int(t["regime"][1:3]))
    print(f"{len(tasks)} episodes to run, {len(done)} already done", file=sys.stderr)
    with ProcessPoolExecutor(args.workers) as pool, out.open("a") as fh:
        for i, row in enumerate(pool.map(run_task, tasks, chunksize=1)):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"  {i + 1}/{len(tasks)} {row['family']} {row['regime']}", file=sys.stderr)
    return 0


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def per_parent(rows: list[dict], key: str, where=lambda r: True) -> dict[int, float]:
    """Per parent: the equal-weight mean over its conditions of (mode - R*) split share. With
    ``key="mean_blocks"`` the mode is the mean of blockA and blockB."""
    acc: dict[int, list[float]] = {}
    for r in rows:
        if not where(r):
            continue
        if key == "mean_blocks":
            v = 0.5 * (r["blockA"]["split_share"] + r["blockB"]["split_share"])
        elif key == "rstar_level":
            acc.setdefault(r["seed"], []).append(r["rstar"]["split_share"])
            continue
        else:
            v = r[key]["split_share"]
        acc.setdefault(r["seed"], []).append(v - r["rstar"]["split_share"])
    return {s: float(np.mean(v)) for s, v in sorted(acc.items())}


def summarize(rows: list[dict]) -> dict:
    """The three rollout numbers per slice, each a paired-bootstrap interval over parents."""
    slices = {"all conditions run": lambda r: True}
    for ret in RETURNS:
        slices[f"return {ret}"] = lambda r, ret=ret: r["regime"].endswith(ret)
    for f in FAMILIES:
        slices[f"{f} ample"] = lambda r, f=f: r["family"] == f and r["regime"].endswith("ample")
    for c in CUTS:
        slices[f"{c} ample"] = lambda r, c=c: r["regime"] == f"{c}_ample"
    out = {}
    for name, where in slices.items():
        sub = [r for r in rows if where(r)]
        if not sub:
            continue
        e = {
            "episodes": len(sub),
            "rstar_mean_share": float(np.mean(list(per_parent(sub, "rstar_level").values()))),
        }
        for label, key in (
            ("oracle_upper_clair", "clair"),
            ("blockA", "blockA"),
            ("blockB", "blockB"),
            ("crossfit_mean_blocks", "mean_blocks"),
            ("two_level_nested", "nested"),
        ):
            if all(k in sub[0] for k in (("blockA", "blockB") if key == "mean_blocks" else (key,))):
                e[label] = interval(np.array(list(per_parent(sub, key).values())))
        e["focal_decisions"] = int(sum(r["clair"]["focal_decisions"] for r in sub if "clair" in r))
        e["changed_clair"] = int(sum(r["clair"]["changed"] for r in sub if "clair" in r))
        e["oracle_hard_violations"] = int(
            sum(r[m]["hard_violations"] for r in sub for m in MODES if m in r)
        )
        out[name] = e
    return out


def cmd_summary(args) -> int:
    rows = load(args.rows)
    s = summarize(rows)
    print(
        json.dumps(
            {"evidence": LABEL, "parents": sorted({r["seed"] for r in rows}), "slices": s}, indent=1
        )
    )
    return 0


def load_decisions(directory: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    by: dict[int, list] = {}
    for p in sorted(Path(directory).glob("*.npz")):
        seed = int(p.stem.rsplit("-", 1)[1])
        z = np.load(p)
        by.setdefault(seed, []).append((z["x"], z["gain"]))
    return {
        s: (np.concatenate([a for a, _ in v]), np.concatenate([g for _, g in v]))
        for s, v in by.items()
    }


def cue_task(task: dict) -> dict:
    from oal.program.f_corpus import generate_manifest, oal_binary

    check_dev_seed(task["seed"])
    manifest = generate_manifest(
        oal_binary(), family_file(task["family"]), task["family"], task["regime"], task["seed"]
    )
    res = episode(
        manifest, task["seed"], task["rule"], None, model=(task["tree"], task["threshold"])
    )
    return {k: task[k] for k in ("seed", "family", "regime")} | {"cue": res}


def cmd_cue(args) -> int:
    """Fit the visible-cue tree on the decisions of one half of the parents, replay it
    closed-loop on the other half's episodes, both ways."""
    from oal.env import native_layout

    rows = load(args.rows)
    dec = load_decisions(args.decisions)
    seeds = sorted({r["seed"] for r in rows})
    half = dict(zip(seeds, halves(len(seeds)).tolist(), strict=True))
    names = feature_names(native_layout())
    tasks, report = [], {"evidence": LABEL, "depth": args.depth, "folds": []}
    for h in (0, 1):
        train = [s for s in seeds if half[s] == h and s in dec]
        x = np.concatenate([dec[s][0] for s in train])
        y = np.concatenate([dec[s][1] for s in train])
        tree = fit_tree(x, y, depth=args.depth, min_leaf=args.min_leaf)
        from oal.explore.bounds import describe_tree

        report["folds"].append(
            {
                "fit_on_half": h,
                "train_parents": len(train),
                "candidate_rows": len(y),
                "rows_with_positive_gain": int((y > TOL).sum()),
                "rows_with_negative_gain": int((y < -TOL).sum()),
                "mean_gain": float(y.mean()),
                "tree": describe_tree(tree, names),
            }
        )
        for r in rows:
            if half[r["seed"]] != h:
                tasks.append(
                    {k: r[k] for k in ("seed", "family", "regime", "rule")}
                    | {"tree": tree, "threshold": args.threshold}
                )
    with ProcessPoolExecutor(args.workers) as pool:
        cue = {(c["seed"], c["family"], c["regime"]): c["cue"] for c in pool.map(cue_task, tasks)}
    for r in rows:
        r["cue"] = cue[(r["seed"], r["family"], r["regime"])]
    report["cue_gain_pp"] = interval(np.array(list(per_parent(rows, "cue").values())))
    report["cue_changed_decisions"] = int(sum(r["cue"]["changed"] for r in rows))
    report["cue_hard_violations"] = int(sum(r["cue"]["hard_violations"] for r in rows))
    if "blockA" in rows[0] and "blockB" in rows[0]:
        report["crossfit_gain_pp"] = interval(
            np.array(list(per_parent(rows, "mean_blocks").values()))
        )
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", default="10000:10030", help="half-open range of development parents")
    r.add_argument("--families", default=",".join(FAMILIES))
    r.add_argument("--cuts", default=",".join(CUTS))
    r.add_argument("--returns", default="ample")
    r.add_argument("--modes", default="clair,blockA,blockB")
    r.add_argument("--log-mode", default="blockA")
    r.add_argument("--rule", default=None)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--out", required=True)
    r.add_argument("--decisions", default=None)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("summary")
    s.add_argument("--rows", required=True)
    s.set_defaults(fn=cmd_summary)
    c = sub.add_parser("cue")
    c.add_argument("--rows", required=True)
    c.add_argument("--decisions", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--depth", type=int, default=3)
    c.add_argument("--min-leaf", type=int, default=30)
    c.add_argument("--threshold", type=float, default=0.0)
    c.add_argument("--workers", type=int, default=6)
    c.set_defaults(fn=cmd_cue)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
