"""Headroom of the stale-advert trust decision of Experiment C (exploratory, outside
OAL-CPU-01).

Reads rows written by ``oal-judgment rows``, the row writer of a pre-release build of the
Experiment C judgment family that is not in this repository (one focal decision per episode: node E runs the focal job, offers it to D or to F, or defers; every valid action is run
to the end with R* everywhere else). One row per (parent, cell); the eight cells cross F's
advert age, F's advertised backlog and F's actual backlog, weighted as in section 4 of the
protocol. Because the episode has one focal decision, the best action of a row is the
whole-episode oracle.

Bounds over the age-aware rule R*_age, all on the weighted split share, paired by parent:

- ``oracle_upper``: the best action of every row on the realized future (salt 0).
- ``salt_crossfit``: choose each row's action on one salt block (1, 2 or 3, 4) and score it on
  the other, both ways. The chooser knows the hidden state (F's actual backlog) but not the
  noise it is scored on.
- ``realized_after_salts``: choose on salts 1-4, score on the realized future.
- ``hidden_cell_crossfit``: the best action per cell (which reveals F's actual backlog) chosen
  on half the parents and scored on the other half.
- ``visible_cell_crossfit``: the same per visible cell (advert age x advertised backlog only):
  the best any table over what E can see about F could do.
- ``visible_cue_tree``: a depth-3 tree on E's view (both adverts, the competing jobs and the
  rule's own estimates for each action), fitted on half the parents, scored on the other half.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oal.explore import LABEL
from oal.explore.bounds import insample_gain, interval
from oal.explore.tables import read_jsonl, repeated_crossfit, repeated_tree

ACTIONS = ("run_local", "offer:D", "offer:F", "defer")
CELLS = tuple(
    f"age{a}-adv_{v}-act_{t}" for a in (2, 90) for v in ("empty", "busy") for t in ("empty", "busy")
)
DEV_PARENTS = (300000, 300128)
TOL = 1e-9
# Columns of the candidates block that carry the rule's own estimates (finish, staged, slack
# and their presence flags onward); the action one-hot and the alias come before them.
ESTIMATE_COLUMNS = slice(8, 18)


def visible_cell(cell: str) -> str:
    return cell.rsplit("-", 1)[0]


def action_shares(row: dict, salts: tuple[int, ...]) -> np.ndarray:
    """Mean split share of each canonical action over ``salts`` (NaN when it is not on the
    menu, -inf when any of its continuations had a hard violation)."""
    out = np.full(len(ACTIONS), np.nan)
    for idx, name in enumerate(row["focal"]["menu"]):
        runs = [r for r in row["outcomes"][str(idx)] if r["salt"] in salts]
        if len(runs) != len(salts):
            raise ValueError(
                f"row {row['parent']} {row['cell']}: salts {salts} are not all present"
            )
        bad = any(r["hard_violations"] > 0 for r in runs)
        out[ACTIONS.index(name)] = -np.inf if bad else float(np.mean([r["share"] for r in runs]))
    return out


def rule_action(row: dict, rule: str) -> int:
    return ACTIONS.index(row["focal"]["menu"][row["rules"][rule]])


def view(row: dict) -> np.ndarray:
    """What E sees at the focal decision: both adverts, the competing jobs, the focal value
    and the estimate columns of the three placing actions."""
    f = row["focal"]
    t = f["time_us"]
    feats = []
    for adv in (f["advert_f"], f["advert_d"]):
        feats += [
            (t - adv["sampled_us"]) / 1e6,
            adv["backlog_us"] / 1e6,
            adv["spare_slots"],
            adv["queue"],
        ]
    feats += [f["others"], f["value"]]
    cands = np.asarray(row["tensors"]["full"]["candidates"], dtype=float)
    for name in ACTIONS[:3]:
        feats += cands[f["menu"].index(name), ESTIMATE_COLUMNS].tolist()
    return np.asarray(feats, dtype=float)


VIEW_NAMES = (
    [f"{p}.{k}" for p in ("advert_f", "advert_d") for k in ("age_s", "backlog_s", "spare", "queue")]
    + ["competing_jobs", "focal_value"]
    + [f"{a}.estimate{i}" for a in ACTIONS[:3] for i in range(10)]
)


def pick(shares: np.ndarray, r: int) -> int:
    """The best action on ``shares``; a tie within 1e-9 keeps the rule's action r."""
    s = np.where(np.isnan(shares), -np.inf, shares)
    top = s.max()
    return r if s[r] >= top - TOL else int(np.argmax(s))


def analyse(
    rows0: list[dict], rows4: list[dict], rule: str, base_rule: str, compare: tuple[str, ...] = ()
) -> dict:
    """The bounds over ``rule``. Each rule in ``compare`` (chosen in the salt-0 rows only) is
    reported as a level, its difference from ``rule`` and the hindsight oracle over it."""
    by0 = {(r["parent"], r["cell"]): r for r in rows0}
    by4 = {(r["parent"], r["cell"]): r for r in rows4}
    parents = sorted({p for p, _ in by0})
    if not all(DEV_PARENTS[0] <= p < DEV_PARENTS[1] for p in parents):
        raise SystemExit("judgment rows contain a parent outside the development namespace")
    w = {c: by0[(parents[0], c)]["weight_ppm"] / 1e6 for c in CELLS}
    n = len(parents)
    # values[p, cell, option]: options are the four actions and, last, the rule's own choice.
    v0 = np.zeros((n, 8, 5))
    feats = np.zeros((n, 8, len(VIEW_NAMES)))
    cross = np.zeros(n)
    oracle = np.zeros(n)
    after = np.zeros(n)
    level = {"rule": np.zeros(n), "base_rule": np.zeros(n)} | {k: np.zeros(n) for k in compare}
    best = np.zeros(n)
    flips = decisive = 0
    for i, p in enumerate(parents):
        for j, c in enumerate(CELLS):
            r0, r4 = by0[(p, c)], by4[(p, c)]
            shared = r0["rules"].keys() & r4["rules"].keys()
            if (
                r0["focal"]["menu"] != r4["focal"]["menu"]
                or not {rule, base_rule} <= shared
                or any(r0["rules"][k] != r4["rules"][k] for k in shared)
            ):
                raise ValueError("the two row files disagree on a focal decision")
            ra = rule_action(r0, rule)
            s0 = action_shares(r0, (0,))
            a, b = action_shares(r4, (1, 2)), action_shares(r4, (3, 4))
            v0[i, j, :4] = np.where(np.isfinite(s0), s0, 0.0)
            v0[i, j, 4] = s0[ra]
            feats[i, j] = view(r0)
            level["rule"][i] += w[c] * s0[ra]
            oracle[i] += w[c] * (v0[i, j, :4].max() - s0[ra])
            level["base_rule"][i] += w[c] * s0[rule_action(r0, base_rule)]
            best[i] += w[c] * v0[i, j, :4].max()
            for k in compare:
                level[k][i] += w[c] * s0[rule_action(r0, k)]
            pa, pb = pick(a, ra), pick(b, ra)
            cross[i] += w[c] * 0.5 * ((b[pa] - b[ra]) + (a[pb] - a[ra]))
            after[i] += w[c] * (s0[pick(action_shares(r4, (1, 2, 3, 4)), ra)] - s0[ra])
            # Decisive: in some block the best set is a proper subset of the actions on the menu
            # (a menu can be shorter than the four canonical actions).
            menu = set(np.flatnonzero(~np.isnan(a)).tolist())
            best_a = set(np.flatnonzero(a >= np.nanmax(a) - TOL).tolist())
            best_b = set(np.flatnonzero(b >= np.nanmax(b) - TOL).tolist())
            if best_a != menu or best_b != menu:
                decisive += 1
                flips += int(best_a != best_b)
    compared = {
        k: {
            "weighted_share": float(level[k].mean()),
            "minus_rule": interval(level[k] - level["rule"]),
            "oracle_upper_over_it": interval(best - level[k]),
        }
        for k in compare
    }
    weights = np.array([w[c] for c in CELLS])
    scaled = v0 * (8 * weights)[None, :, None]
    vis = sorted({visible_cell(c) for c in CELLS})
    vvis = np.zeros((n, len(vis), 5))
    for j, c in enumerate(CELLS):
        vvis[:, vis.index(visible_cell(c))] += len(vis) * w[c] * v0[:, j]
    hidden, _ = repeated_crossfit(scaled, 4)
    visible, kept = repeated_crossfit(vvis, 4)
    tree = repeated_tree(feats, scaled, 4, depth=3, min_leaf=20)
    m = vvis.mean(axis=0)
    out = {
        "evidence": LABEL,
        "rule": rule,
        "base_rule": base_rule,
        "parents": n,
        "seeds": [parents[0], parents[-1]],
        "weights": w,
        "rule_weighted_share": float(level["rule"].mean()),
        "base_rule_weighted_share": float(level["base_rule"].mean()),
        "rule_minus_base_rule": interval(level["rule"] - level["base_rule"]),
        "oracle_upper": interval(oracle),
        "salt_crossfit": interval(cross),
        "realized_after_salts": interval(after),
        "hidden_cell_in_sample": interval(insample_gain(scaled, 4)),
        "hidden_cell_crossfit": interval(hidden),
        "visible_cell_in_sample": interval(insample_gain(vvis, 4)),
        "visible_cell_crossfit": interval(visible),
        "visible_cell_keeps_rule": float(kept.mean()),
        "visible_cue_tree": interval(tree),
        "best_action_per_visible_cell": {
            vc: f"{([*ACTIONS, 'rule'])[int(m[k].argmax())]} ({100 * (m[k].max() - m[k, 4]):+.2f})"
            for k, vc in enumerate(vis)
        },
        "decisive_rows": decisive,
        "best_set_differs_between_salt_blocks": flips,
    }
    if compare:
        out["compared_rules"] = compared
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--salt0", required=True, help="rows of `oal-judgment rows --salts 0`")
    p.add_argument("--salts", required=True, help="rows of `oal-judgment rows --salts 1,2,3,4`")
    p.add_argument("--rule", default="edf_pull_age[b=0.5]")
    p.add_argument("--base-rule", default="edf_pull")
    p.add_argument(
        "--compare-rule",
        action="append",
        default=[],
        help="another rule chosen in the salt-0 rows, reported as a level (repeatable)",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    res = analyse(
        read_jsonl(args.salt0),
        read_jsonl(args.salts),
        args.rule,
        args.base_rule,
        tuple(args.compare_rule),
    )
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
