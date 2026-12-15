"""Headroom of two table-shaped decisions from development rows (exploratory, outside
OAL-CPU-01).

``rules``: choose one of Experiment A's six placement rules per condition instead of the tuned
rule R* everywhere (rows of ``run_a.sh dev``). ``response``: choose one of Experiment B's four
lost-receipt response policies per condition instead of one policy everywhere (rows of
``run_b.sh dev``). Both read rows only; nothing is simulated here.

The baseline of ``response`` is, by default, the best single policy of each slice on the same
rows (``query_deadline`` on all 48 cells, which is also the protocol's primary policy). As the
policy with the highest mean it gives the smallest hindsight oracle of any fixed baseline;
``--baseline`` fixes it instead, to show how much the answer depends on that choice.

For each: the per-parent oracle (upper bound), the per-cell choice made and scored on the same
parents (shown to expose the winner's curse), the cross-fitted per-cell choice averaged over
repeated half splits, and a depth-2 tree on visible regime features fitted on one half and
scored on the other. Intervals are paired bootstraps over parents.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oal.explore import LABEL
from oal.explore.bounds import (
    SPLIT_SEED,
    crossfit_gain,
    halves,
    insample_gain,
    interval,
    oracle_gain,
    tree_gain,
)

RULES = ("local_only", "static_split", "greedy_pull", "edf_pull", "earliest_delivery")
RESPONSES = ("trust", "retry_immediately", "query_first", "query_deadline")
# What a node can read at the cut from its queue, its contact forecast and its own resource
# state. Hidden draws (the derating, the receipt-loss rate, service jitter) are left out.
A_VISIBLE = (
    "cohort_jobs",
    "outage_s",
    "input_ratio",
    "concentrated",
    "stale_age_s",
    "return_capacity_ppm",
    "finite_energy",
    "thermal_limit",
    "competing_ppm",
)
SPLITS = 200


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def table(rows: list[dict], options: list[str], context, value: str, option: str = "policy"):
    """values[parent, context, option] with the sorted parents and contexts."""
    seeds = sorted({r["seed"] for r in rows})
    ctxs = sorted({context(r) for r in rows})
    v = np.full((len(seeds), len(ctxs), len(options)), np.nan)
    si = {s: i for i, s in enumerate(seeds)}
    ci = {c: i for i, c in enumerate(ctxs)}
    oi = {o: i for i, o in enumerate(options)}
    for r in rows:
        if r[option] in oi:
            v[si[r["seed"]], ci[context(r)], oi[r[option]]] = float(r[value])
    if np.isnan(v).any():
        raise ValueError("the table is incomplete: some (parent, context, option) has no row")
    return v, seeds, ctxs


def repeated_crossfit(values: np.ndarray, baseline: int, splits: int = SPLITS):
    """Cross-fitted per-context gain averaged over ``splits`` keyed half splits, per parent,
    and how often each context's choice was the baseline."""
    g = np.zeros(values.shape[0])
    kept = np.zeros(values.shape[1])
    for k in range(splits):
        gain, picks = crossfit_gain(values, baseline, halves(values.shape[0], SPLIT_SEED + k))
        g += gain
        kept += (picks == baseline).mean(axis=0)
    return g / splits, kept / splits


def repeated_tree(features: np.ndarray, values: np.ndarray, baseline: int, splits: int = 20, **kw):
    g = np.zeros(values.shape[0])
    for k in range(splits):
        gain, _ = tree_gain(
            features, values, baseline, halves(values.shape[0], SPLIT_SEED + k), **kw
        )
        g += gain
    return g / splits


def bounds(values: np.ndarray, baseline: int, features: np.ndarray | None, **kw) -> dict:
    out = {
        "parents": int(values.shape[0]),
        "contexts": int(values.shape[1]),
        "baseline_mean": float(values[:, :, baseline].mean()),
        "option_means": [float(x) for x in values.mean(axis=(0, 1))],
        "oracle_upper": interval(oracle_gain(values, baseline)),
        "per_cell_in_sample": interval(insample_gain(values, baseline)),
    }
    g, kept = repeated_crossfit(values, baseline)
    out["per_cell_crossfit"] = interval(g)
    out["crossfit_keeps_baseline"] = float(kept.mean())
    if features is not None:
        out["visible_cue_tree"] = interval(repeated_tree(features, values, baseline, **kw))
    return out


def a_features(parents: list[dict], seeds: list, ctxs: list) -> np.ndarray:
    by = {(p["seed"], p["scenario_family"], p["regime"]): p["draws"] for p in parents}
    f = np.zeros((len(seeds), len(ctxs), len(A_VISIBLE)))
    for i, s in enumerate(seeds):
        for j, (fam, reg) in enumerate(ctxs):
            d = by[(s, fam, reg)]
            row = {
                "cohort_jobs": d["jobs_max"],
                "outage_s": d["outage_s"],
                "input_ratio": d["input_ratio"],
                "concentrated": float(d["placement"] == "concentrated"),
                "stale_age_s": d["stale_age_s"],
                "return_capacity_ppm": d["return_capacity_ppm"],
                "finite_energy": float(d["energy"] != "none"),
                "thermal_limit": float(d["thermal"] != "unconstrained"),
                "competing_ppm": d["competing_ppm"],
            }
            f[i, j] = [float(row[k]) for k in A_VISIBLE]
    return f


def cmd_rules(args) -> int:
    rows = read_jsonl(args.rows)
    rstar = json.loads(Path(args.rstar).read_text())
    options = [*RULES, rstar["resource_aware"]]
    base = options.index(rstar["rstar"])
    parents = read_jsonl(args.parents)
    out = {"evidence": LABEL, "options": options, "baseline": rstar["rstar"], "slices": {}}
    slices = {
        "nine ample conditions (primary aggregate)": lambda r: r["regime"].endswith("ample"),
        "all 36 conditions": lambda r: True,
        "scarce": lambda r: r["regime"].endswith("scarce"),
        "uncut": lambda r: r["regime"].endswith("uncut"),
    }
    for name, where in slices.items():
        sub = [r for r in rows if where(r)]
        v, seeds, ctxs = table(
            sub, options, lambda r: (r["scenario_family"], r["regime"]), "split_share"
        )
        f = a_features(parents, seeds, ctxs)
        e = bounds(v, base, f, depth=2, min_leaf=10)
        e["seeds"] = [seeds[0], seeds[-1]]
        m = v.mean(axis=0)
        e["best_rule_per_cell"] = {
            f"{c[0]} {c[1]}": f"{options[int(m[j].argmax())]} ({100 * (m[j].max() - m[j, base]):+.2f})"
            for j, c in enumerate(ctxs)
        }
        out["slices"][name] = e
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def b_context(r: dict) -> tuple:
    return (r["workload"], r["regime"], r["deadline_mode"], float(r["gap_minutes"]))


def cmd_response(args) -> int:
    rows = read_jsonl(args.rows)
    options = list(RESPONSES)
    names = sorted({r["policy"] for r in rows})
    if set(names) != set(options):
        raise SystemExit(f"unexpected response policies: {names}")
    out = {"evidence": LABEL, "options": options, "slices": {}}
    if args.baseline is not None:
        out["fixed_baseline"] = args.baseline
    slices = {
        "all 48 cells": lambda r: True,
        "gap <= 30 min": lambda r: r["gap_minutes"] <= 30,
        "gap 60 min": lambda r: r["gap_minutes"] == 60,
        "gap >= 120 min": lambda r: r["gap_minutes"] >= 120,
        "light": lambda r: r["workload"] == "light",
        "heavy": lambda r: r["workload"] == "heavy",
    }
    cause = {r["seed"]: r["hidden_cause"] for r in rows}
    for name, where in slices.items():
        sub = [r for r in rows if where(r)]
        v, seeds, ctxs = table(sub, options, b_context, "success")
        if args.baseline is None:
            base = int(v.mean(axis=(0, 1)).argmax())
        else:
            base = options.index(args.baseline)
        f = np.zeros((len(seeds), len(ctxs), 4))
        for j, c in enumerate(ctxs):
            f[:, j] = [
                float(c[0] == "heavy"),
                float(c[1] == "shared"),
                float(c[2] != "fixed"),
                c[3],
            ]
        e = bounds(v, base, f, depth=2, min_leaf=20)
        e["baseline"] = options[base]
        e["seeds"] = [seeds[0], seeds[-1]]
        e["success_by_policy"] = dict(zip(options, e.pop("option_means"), strict=True))
        # What the hidden cause would add: the best policy per (cell, cause), chosen and scored
        # on the same parents (an upper bound on any cue that reveals the cause).
        g = np.zeros(len(seeds))
        for hc in sorted(set(cause.values())):
            m = np.array([cause[s] == hc for s in seeds])
            g[m] = insample_gain(v[m], base)
        e["per_cell_and_hidden_cause_in_sample"] = interval(g)
        e["success_by_hidden_cause"] = {
            hc: dict(
                zip(
                    options,
                    v[np.array([cause[s] == hc for s in seeds])].mean(axis=(0, 1)).tolist(),
                    strict=True,
                )
            )
            for hc in sorted(set(cause.values()))
        }
        out["slices"][name] = e
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rules")
    r.add_argument("--rows", required=True)
    r.add_argument("--parents", required=True)
    r.add_argument("--rstar", required=True, help="the rstar.json written beside the rows")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_rules)
    b = sub.add_parser("response")
    b.add_argument("--rows", required=True)
    b.add_argument(
        "--baseline",
        choices=RESPONSES,
        default=None,
        help="a fixed baseline policy (default: the best single policy of each slice)",
    )
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_response)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
