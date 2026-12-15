"""Experiment A analysis: rule-policy performance during a split.

Protocol OAL-CPU-01, docs/preregistration.md, section 2. Reads the JSONL rows of
``oal sweep`` over the three A families (36 conditions per parent) and produces:

- ``tune``: the nine-point resource-aware grid and the strongest rule R* on development
  parents, written to ``experiments/program/frozen/rstar.json`` with the whole grid.
- ``analyse``: the primary aggregate (weight 1/9 on each ample stressed condition), all 15
  pairwise paired differences with Bonferroni-adjusted percentile intervals from 50,000
  resamples of whole parents (PCG64 seed 20261214), the four-part qualification rule,
  Table A1, Figures A1-A3 (inline SVG files the HTML report can include), per-regime
  descriptive intervals, role frequencies, cost and the sample-size check.

A confirmatory verdict is printed only for a complete parent matrix on the held-out
evaluation namespace. Development seeds are labelled development; an incomplete matrix is
reported as a pilot and its incomplete parents are excluded from inference. Every outcome
number is simulated (engine episodes under declared synthetic scenarios); cost numbers read
from the sweep's run manifest are measured on the machine that ran it.

    python -m oal.program.a_rules tune --rows ROWS.jsonl --out rstar.json
    python -m oal.program.a_rules analyse --rows ROWS.jsonl --rstar rstar.json --out DIR \\
        [--parents PARENTS.jsonl] [--run-manifest ROWS.jsonl.run.json] [--expect dev|eval]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from ..report.html import CSS
from ..report.svg import Chart, legend_swatch, nice_ticks
from ..stats import bootstrap_means, paired_sample_size, rule_sample_size, worst_tail
from ..stats.paired import _BLOCK_ELEMENTS, percentile_interval
from . import seeds as seedreg
from .freeze import analysis_binding

REPO = Path(__file__).resolve().parents[3]
POLICY_MANIFEST = REPO / "experiments" / "program" / "a_policies.toml"

FAMILIES = ("prereg_a1", "prereg_a2", "prereg_a3")
FAMILY_LABEL = {"prereg_a1": "A1", "prereg_a2": "A2", "prereg_a3": "A3"}
CUT_MINUTES = (2, 10, 30)
RETURNS = ("ample", "scarce", "impossible", "uncut")
CONDITIONS: tuple[tuple[str, str], ...] = tuple(
    (f, f"c{m:02d}_{r}") for f in FAMILIES for m in CUT_MINUTES for r in RETURNS
)
PRIMARY: tuple[tuple[str, str], ...] = tuple(c for c in CONDITIONS if c[1].endswith("_ample"))
PRIMARY_WEIGHT = 1.0 / len(PRIMARY)

DEVELOPMENT = "development"
EVALUATION = "evaluation"
OTHER = "other"


def condition_label(c: tuple[str, str]) -> str:
    f, reg = c
    m = int(reg[1:3])
    return f"{FAMILY_LABEL[f]} {m}m {reg[4:]}"


# ----------------------------------------------------------------------------- inputs


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_policies(path: str | Path = POLICY_MANIFEST) -> dict:
    with Path(path).open("rb") as fh:
        m = tomllib.load(fh)
    if m.get("schema") != 1:
        raise ValueError(f"{path}: schema must be 1")
    return m


def grid_specs(manifest: Mapping) -> list[tuple[int, int, str]]:
    """``(energy multiplier, thermal multiplier, spec)`` for the nine grid points."""
    ra = manifest["resource_aware"]
    ref = int(ra["reference_service_s"])
    out = []
    for e in ra["energy_multipliers"]:
        for t in ra["thermal_multipliers"]:
            spec = ra["spec_template"].format(soc_pen=int(e) * ref, temp_pen=int(t) * ref)
            out.append((int(e), int(t), spec))
    return out


def fixed_specs(manifest: Mapping) -> list[str]:
    """The five policies frozen without tuning, in protocol order."""
    return [p["spec"] for p in manifest["policy"] if not p.get("tuned")]


def protocol_order(manifest: Mapping, ra_spec: str) -> list[str]:
    """The six contenders in protocol order, with the chosen resource-aware spec."""
    return [ra_spec if p.get("tuned") else p["spec"] for p in manifest["policy"]]


def short_name(spec: str) -> str:
    if spec.startswith("resource_aware["):
        knobs = dict(kv.split("=") for kv in spec[spec.index("[") + 1 : -1].split(","))
        e = int(knobs.get("soc_pen", 0)) // 60
        t = int(knobs.get("temp_pen", 0)) // 60
        return f"resource_aware(E{e},T{t})"
    return spec


# ----------------------------------------------------------------------------- matrix


@dataclass
class Matrix:
    """Rows indexed by ``(policy, family, regime, seed)``."""

    rows: dict[tuple[str, str, str, int], dict]
    seeds: tuple[int, ...]
    policies: tuple[str, ...]
    missing: tuple[tuple[str, str, str, int], ...]
    complete_seeds: tuple[int, ...]
    duplicates: int
    # value() memo: the analysis asks for the same column of the same cell many times (about
    # half of 5,076 calls at 1,024 parents repeat). Rows are never changed after
    # build_matrix, and callers get a copy, so a cached column is always the computed one.
    _values: dict = field(default_factory=dict, repr=False, compare=False)
    _cells: dict = field(default_factory=dict, repr=False, compare=False)

    def value(self, policy: str, cond: tuple[str, str], column: str, seeds: Sequence[int]):
        seeds = tuple(seeds)
        key = (policy, cond, column, seeds)
        col = self._values.get(key)
        if col is None:
            cell = self._cells.get((policy, cond, seeds))
            if cell is None:
                f, reg = cond
                cell = [self.rows[(policy, f, reg, s)] for s in seeds]
                self._cells[(policy, cond, seeds)] = cell
            col = np.array([float(r.get(column) or 0.0) for r in cell])
            self._values[key] = col
        return col.copy()


def build_matrix(
    rows: Iterable[dict], policies: Sequence[str], seeds: Sequence[int] | None = None
) -> Matrix:
    """Index rows; find every missing ``(policy, condition, parent)`` cell.

    ``seeds`` defaults to every seed present. A parent is complete when all 36 conditions
    exist for every requested policy.
    """
    idx: dict[tuple[str, str, str, int], dict] = {}
    dup = 0
    for r in rows:
        k = (r["policy"], r["scenario_family"], r["regime"], int(r["seed"]))
        if k in idx:
            dup += 1
        idx[k] = r
    if seeds is None:
        seeds = sorted({k[3] for k in idx})
    missing = []
    complete = []
    for s in seeds:
        ok = True
        for p in policies:
            for f, reg in CONDITIONS:
                if (p, f, reg, s) not in idx:
                    missing.append((p, f, reg, s))
                    ok = False
        if ok:
            complete.append(s)
    return Matrix(idx, tuple(seeds), tuple(policies), tuple(missing), tuple(complete), dup)


def primary_scores(m: Matrix, policy: str, seeds: Sequence[int], column: str = "split_share"):
    """Per-parent primary aggregate: sum over the nine ample conditions of S / 9."""
    out = np.zeros(len(seeds))
    for c in PRIMARY:
        out += PRIMARY_WEIGHT * m.value(policy, c, column, seeds)
    return out


def violations(m: Matrix, policy: str, seeds: Sequence[int]) -> int:
    return int(sum(m.value(policy, c, "hard_violations", seeds).sum() for c in CONDITIONS))


# ----------------------------------------------------------------------------- tuning


def tune(rows: list[dict], manifest: Mapping, seeds: Sequence[int]) -> dict:
    """The resource-aware grid and R* on development parents (protocol section 2)."""
    grid = grid_specs(manifest)
    fixed = fixed_specs(manifest)
    all_specs = fixed + [g[2] for g in grid]
    m = build_matrix(rows, all_specs, seeds)
    if m.missing:
        raise ValueError(
            f"tuning needs a complete development matrix; {len(m.missing)} cells missing, "
            f"first {m.missing[0]}"
        )
    grid_out = []
    for e, t, spec in grid:
        agg = primary_scores(m, spec, seeds)
        grid_out.append(
            {
                "energy_multiplier": e,
                "thermal_multiplier": t,
                "spec": spec,
                "mean_split_share": float(agg.mean()),
                "per_condition": {
                    condition_label(c): float(m.value(spec, c, "split_share", seeds).mean())
                    for c in PRIMARY
                },
                "hard_violations": violations(m, spec, seeds),
                "total_penalty": e + t,
            }
        )
    eligible = [g for g in grid_out if g["hard_violations"] == 0]
    if not eligible:
        raise ValueError("no resource-aware configuration has zero hard violations")
    best = max(
        eligible,
        key=lambda g: (
            g["mean_split_share"],
            -g["total_penalty"],
            -g["energy_multiplier"],
            -g["thermal_multiplier"],
        ),
    )
    contenders = protocol_order(manifest, best["spec"])
    means = {p: float(primary_scores(m, p, seeds).mean()) for p in contenders}
    top = max(means.values())
    rstar = next(p for p in contenders if means[p] == top)
    return {
        "schema": "oal.program.a.rstar/1",
        "protocol": "OAL-CPU-01",
        "evidence": "simulated",
        "seeds": {"namespace": "split_dev", "count": len(seeds), "list": list(seeds)},
        "selection_rule": (
            "resource-aware: highest mean split share on the nine ample conditions (weight "
            "1/9) subject to zero hard violations, ties by lower total penalty then "
            "lexicographic (energy, thermal); R*: highest mean among the six contenders, "
            "exact ties in protocol order"
        ),
        "grid": grid_out,
        "resource_aware": best["spec"],
        "contenders": [
            {"spec": p, "name": short_name(p), "mean_split_share": means[p]} for p in contenders
        ],
        "rstar": rstar,
        "rstar_name": short_name(rstar),
        "in_sample_note": (
            "Development means are in-sample for the tuned resource-aware rule and optimistic."
        ),
    }


# ----------------------------------------------------------------------------- bootstrap


def bootstrap_matrix(x: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Bootstrap means of every column of ``x`` [n, k] from the same resampled parents that
    :func:`oal.stats.bootstrap_means` draws for ``(n_resamples, seed)``, computed as
    count-weighted sums so thousands of columns stay fast. Equal to ``bootstrap_means`` up
    to floating-point summation order."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    rng = np.random.default_rng(seed)
    out = np.empty((n_resamples, k))
    block = max(1, _BLOCK_ELEMENTS // n)
    for start in range(0, n_resamples, block):
        stop = min(n_resamples, start + block)
        idx = rng.integers(0, n, size=(stop - start, n))
        counts = np.zeros((stop - start, n))
        np.add.at(counts, (np.arange(stop - start)[:, None], idx), 1.0)
        out[start:stop] = counts @ x / n
    return out


@dataclass(frozen=True)
class Diff:
    policy: str
    baseline: str
    estimate: float
    lower: float
    upper: float
    confidence: float
    n: int
    sd: float

    def as_dict(self) -> dict:
        return {
            "policy": self.policy,
            "baseline": self.baseline,
            "estimate_pp": self.estimate,
            "lower_pp": self.lower,
            "upper_pp": self.upper,
            "confidence": self.confidence,
            "parents": self.n,
            "sd_pp": self.sd,
        }


def pairwise(
    scores: Mapping[str, np.ndarray], order: Sequence[str], n_resamples: int, seed: int, conf: float
) -> dict[tuple[str, str], Diff]:
    """All pairs ``(A, B)`` with A before B in ``order``: ``D_i = 100 (S_A - S_B)``, one
    shared resample of whole parents, percentile intervals at ``conf``."""
    return pairwise_levels(scores, order, n_resamples, seed, (conf,))[0]


def pairwise_levels(
    scores: Mapping[str, np.ndarray],
    order: Sequence[str],
    n_resamples: int,
    seed: int,
    confs: Sequence[float],
) -> list[dict[tuple[str, str], Diff]]:
    """:func:`pairwise` at each level in ``confs``, from one bootstrap. The resample depends
    only on ``(n_resamples, seed)`` and the data, so each table equals a lone ``pairwise``
    call at that level; drawing it once halves the cost of the adjusted and marginal pair."""
    pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1 :]]
    d = np.stack([100.0 * (scores[a] - scores[b]) for a, b in pairs], axis=1)
    boot = bootstrap_means(d, n_resamples, seed)
    n = d.shape[0]
    out = []
    for conf in confs:
        lo, hi = percentile_interval(boot, conf)
        out.append(
            {
                (a, b): Diff(
                    a,
                    b,
                    float(d[:, j].mean()),
                    float(lo[j]),
                    float(hi[j]),
                    conf,
                    n,
                    float(d[:, j].std(ddof=1)) if n > 1 else 0.0,
                )
                for j, (a, b) in enumerate(pairs)
            }
        )
    return out


def oriented(diffs: Mapping[tuple[str, str], Diff], a: str, b: str) -> Diff:
    """``a - b`` from a pairwise table that holds either orientation."""
    if (a, b) in diffs:
        return diffs[(a, b)]
    d = diffs[(b, a)]
    return Diff(a, b, -d.estimate, -d.upper, -d.lower, d.confidence, d.n, d.sd)


# ----------------------------------------------------------------------------- the rule


def qualification(
    diffs: Mapping[tuple[str, str], Diff],
    means: Mapping[str, float],
    viols: Mapping[str, int],
    adaptive: Sequence[str],
    local: str,
    static: str,
    improvement: float = 5.0,
    noninferiority: float = 2.0,
) -> dict:
    """The four-part rule of protocol section 2, "Analysis and decision"."""
    checks = {}
    for p in adaptive:
        dl, ds = oriented(diffs, p, local), oriented(diffs, p, static)
        checks[p] = {
            "gain_vs_local_pp": dl.estimate,
            "gain_vs_static_pp": ds.estimate,
            "c1_gain_at_least_5": dl.estimate >= improvement and ds.estimate >= improvement,
            "lower_vs_local_pp": dl.lower,
            "lower_vs_static_pp": ds.lower,
            "c2_lower_bounds_above_zero": dl.lower > 0 and ds.lower > 0,
            "hard_violations": viols[p],
            "c3_zero_violations": viols[p] == 0,
        }
    eligible = [
        p
        for p in adaptive
        if all(
            checks[p][c]
            for c in ("c1_gain_at_least_5", "c2_lower_bounds_above_zero", "c3_zero_violations")
        )
    ]
    best = max(eligible, key=lambda p: (means[p], -list(adaptive).index(p))) if eligible else None
    qualifying = []
    for p in adaptive:
        if best is None:
            checks[p]["c4_within_2_of_best"] = None
            checks[p]["lower_vs_best_pp"] = None
            continue
        if p == best:
            ok, lb = True, 0.0
        else:
            d = oriented(diffs, p, best)
            ok, lb = d.lower >= -noninferiority, d.lower
        checks[p]["lower_vs_best_pp"] = lb
        checks[p]["c4_within_2_of_best"] = ok
        if p in eligible and ok:
            qualifying.append(p)
    return {
        "best_eligible": best,
        "qualifying": qualifying,
        "primary_hypothesis_supported": bool(qualifying),
        "checks": checks,
    }


# ----------------------------------------------------------------------------- report


def mode_of(seeds: Sequence[int], reg: Mapping) -> str:
    spaces = {seedreg.namespace_of(reg, int(s)) for s in seeds}
    if spaces == {"split_dev"}:
        return DEVELOPMENT
    if spaces == {"split_eval"}:
        return EVALUATION
    return OTHER


def role_frequencies(parents: Iterable[dict]) -> dict:
    """Counts per family of each role, over distinct parents (first regime seen)."""
    seen: set[tuple[str, int]] = set()
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for p in parents:
        if "roles" not in p:
            continue
        k = (p["scenario_family"], int(p["seed"]))
        if k in seen:
            continue
        seen.add(k)
        r = p["roles"]
        f = out[p["scenario_family"]]
        f["placement"]["concentrated" if len(r["holders"]) == 1 else "spread"] += 1
        f["holder"]["+".join(r["holders"])] += 1
        f["derated"][str(r.get("derated"))] += 1
        f["bridge"][r["bridge"]] += 1
        f["returner"][r["returner"]] += 1
        f["interrupted"]["yes" if r.get("interrupted") else "no"] += 1
        f["combined"]["yes" if r.get("combined") else "no"] += 1
        f["input_ratio"][str(p["draws"].get("input_ratio"))] += 1
    return {fam: {k: dict(sorted(v.items())) for k, v in d.items()} for fam, d in out.items()}


def _fmt(v, digits=3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "n/a"
        return f"{v:.{digits}f}"
    return str(v)


def _pp(d: Diff | None) -> str:
    if d is None:
        return "n/a"
    return f"{d.estimate:+.2f} [{d.lower:+.2f}, {d.upper:+.2f}]"


TABLE_COLUMNS = (
    "policy",
    "condition",
    "parents",
    "mean_split_share",
    "mean_on_time_share",
    "vs_local_pp",
    "vs_static_pp",
    "vs_rstar_pp",
    "interval",
    "p5_split_share",
    "bottom5_mean_split_share",
    "hard_violations",
    "fallbacks",
    "control_bytes_mean",
    "duplicate_compute_s_mean",
    "reserve_crossings",
    "thermal_throttles",
    "thermal_throttle_s_mean",
)


def table_a1(
    m: Matrix,
    order: Sequence[str],
    seeds: Sequence[int],
    rstar: str,
    local: str,
    static: str,
    agg_diffs: Mapping[tuple[str, str], Diff],
    cond_diffs: Mapping[tuple[str, tuple[str, str], str], Diff],
) -> list[dict]:
    """One row per policy and condition, plus the weighted aggregate per policy."""
    out = []
    for p in order:
        agg = primary_scores(m, p, seeds)
        ot = primary_scores(m, p, seeds, "on_time_share")
        tail = worst_tail(agg)

        def agg_sum(col: str, conds=PRIMARY, p=p) -> float:
            return float(sum(m.value(p, c, col, seeds).sum() for c in conds))

        def agg_mean(col: str, conds=PRIMARY, p=p) -> float:
            return agg_sum(col, conds, p) / (len(conds) * len(seeds))

        out.append(
            {
                "policy": short_name(p),
                "condition": "PRIMARY aggregate (9 ample, w=1/9)",
                "parents": len(seeds),
                "mean_split_share": float(agg.mean()),
                "mean_on_time_share": float(ot.mean()),
                "vs_local_pp": None if p == local else oriented(agg_diffs, p, local),
                "vs_static_pp": None if p == static else oriented(agg_diffs, p, static),
                "vs_rstar_pp": None if p == rstar else oriented(agg_diffs, p, rstar),
                "interval": "Bonferroni-adjusted, 15 comparisons",
                "p5_split_share": float(np.quantile(agg, 0.05)),
                "bottom5_mean_split_share": tail.bottom_mean,
                "hard_violations": int(agg_sum("hard_violations", CONDITIONS)),
                "fallbacks": int(agg_sum("fallbacks", CONDITIONS)),
                "control_bytes_mean": agg_mean("control_bytes"),
                "duplicate_compute_s_mean": agg_mean("duplicate_compute_s"),
                "reserve_crossings": int(agg_sum("reserve_crossings")),
                "thermal_throttles": int(agg_sum("thermal_throttles")),
                "thermal_throttle_s_mean": agg_mean("thermal_throttle_s"),
            }
        )
        for c in CONDITIONS:
            s = m.value(p, c, "split_share", seeds)
            tail = worst_tail(s)
            out.append(
                {
                    "policy": short_name(p),
                    "condition": condition_label(c),
                    "parents": len(seeds),
                    "mean_split_share": float(s.mean()),
                    "mean_on_time_share": float(m.value(p, c, "on_time_share", seeds).mean()),
                    "vs_local_pp": cond_diffs.get((p, c, local)),
                    "vs_static_pp": cond_diffs.get((p, c, static)),
                    "vs_rstar_pp": cond_diffs.get((p, c, rstar)),
                    "interval": "descriptive marginal 95%",
                    "p5_split_share": float(np.quantile(s, 0.05)),
                    "bottom5_mean_split_share": tail.bottom_mean,
                    "hard_violations": int(m.value(p, c, "hard_violations", seeds).sum()),
                    "fallbacks": int(m.value(p, c, "fallbacks", seeds).sum()),
                    "control_bytes_mean": float(m.value(p, c, "control_bytes", seeds).mean()),
                    "duplicate_compute_s_mean": float(
                        m.value(p, c, "duplicate_compute_s", seeds).mean()
                    ),
                    "reserve_crossings": int(m.value(p, c, "reserve_crossings", seeds).sum()),
                    "thermal_throttles": int(m.value(p, c, "thermal_throttles", seeds).sum()),
                    "thermal_throttle_s_mean": float(
                        m.value(p, c, "thermal_throttle_s", seeds).mean()
                    ),
                }
            )
    return out


def condition_diffs(
    m: Matrix,
    order: Sequence[str],
    seeds: Sequence[int],
    baselines: Sequence[str],
    n_resamples: int,
    seed: int,
) -> dict[tuple[str, tuple[str, str], str], Diff]:
    """Marginal 95% intervals per condition, descriptive: one shared resample of whole
    parents across every condition, policy and baseline."""
    keys, cols = [], []
    for c in CONDITIONS:
        for b in baselines:
            base = m.value(b, c, "split_share", seeds)
            for p in order:
                if p == b:
                    continue
                keys.append((p, c, b))
                cols.append(100.0 * (m.value(p, c, "split_share", seeds) - base))
    x = np.stack(cols, axis=1)
    boot = bootstrap_matrix(x, n_resamples, seed)
    lo, hi = percentile_interval(boot, 0.95)
    n = x.shape[0]
    return {
        k: Diff(
            k[0],
            k[2],
            float(x[:, j].mean()),
            float(lo[j]),
            float(hi[j]),
            0.95,
            n,
            float(x[:, j].std(ddof=1)) if n > 1 else 0.0,
        )
        for j, k in enumerate(keys)
    }


def table_csv(rows: Sequence[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(TABLE_COLUMNS)
    for r in rows:
        w.writerow([_pp(r[c]) if c.endswith("_pp") else _fmt(r[c], 4) for c in TABLE_COLUMNS])
    return buf.getvalue()


def table_markdown(rows: Sequence[dict], aggregate_only: bool = False) -> str:
    cols = (
        "policy",
        "condition",
        "parents",
        "mean_split_share",
        "mean_on_time_share",
        "vs_local_pp",
        "vs_static_pp",
        "vs_rstar_pp",
        "p5_split_share",
        "bottom5_mean_split_share",
        "hard_violations",
        "fallbacks",
        "reserve_crossings",
        "thermal_throttle_s_mean",
    )
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        if aggregate_only and not r["condition"].startswith("PRIMARY"):
            continue
        cells = []
        for c in cols:
            v = r[c]
            cells.append(_pp(v) if c.endswith("_pp") else _fmt(v, 3))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figures


def _series(order: Sequence[str], p: str) -> int:
    return list(order).index(p)


def figure_a1(
    order: Sequence[str],
    adaptive: Sequence[str],
    baseline: str,
    cond_diffs: Mapping,
    agg_diffs: Mapping,
    m: Matrix,
    seeds: Sequence[int],
    mode: str,
) -> str:
    """Forest plot: paired difference against ``baseline`` by family and outage, primary
    ample conditions, plus the aggregate with its Bonferroni-adjusted interval."""
    labels = [f"{FAMILY_LABEL[f]} {reg[1:3].lstrip('0')}m" for f, reg in PRIMARY] + ["Aggregate"]
    vals = []
    for p in adaptive:
        for c in PRIMARY:
            d = cond_diffs[(p, c, baseline)]
            vals += [d.lower, d.upper]
        d = oriented(agg_diffs, p, baseline)
        vals += [d.lower, d.upper]
    lo, hi = min(vals + [-2.0]), max(vals + [5.0])
    yt = nice_ticks(lo, hi, 6)
    chart = Chart(
        x_domain=(-0.5, len(labels) - 0.5),
        y_domain=(yt[0], yt[-1]),
        x_label="Family and cut (ample return); last: weighted aggregate",
        y_label=f"Paired difference vs {short_name(baseline)}, pp",
        width=760,
        height=340,
        margin=(14, 70, 48, 58),
    )
    chart.axes(list(range(len(labels))), yt, x_fmt=lambda v: labels[round(v)])
    chart.hline(0.0, "0")
    chart.hline(5.0, "+5")
    chart.hline(-2.0, "-2")
    k = len(adaptive)
    for i, p in enumerate(adaptive):
        dx = (i - (k - 1) / 2) * 9
        s = _series(order, p)
        for j, c in enumerate(PRIMARY):
            d = cond_diffs[(p, c, baseline)]
            chart.interval(j, d.lower, d.upper, s, dx)
            chart.marker(
                j,
                d.estimate,
                s,
                dx=dx,
                title=f"{short_name(p)} {condition_label(c)}: {_pp(d)} (descriptive 95%)",
            )
        d = oriented(agg_diffs, p, baseline)
        chart.interval(len(PRIMARY), d.lower, d.upper, s, dx)
        chart.marker(
            len(PRIMARY),
            d.estimate,
            s,
            dx=dx,
            title=f"{short_name(p)} aggregate: {_pp(d)} (Bonferroni {d.confidence:.4f})",
        )
    return chart.render(
        f"Figure A1: paired differences vs {short_name(baseline)} ({mode}, simulated)",
        f"{len(seeds)} parents. Per-condition intervals are descriptive marginal 95%; the "
        "aggregate interval is Bonferroni-adjusted over 15 comparisons. Reference lines at "
        "0, +5 and -2 percentage points.",
    )


def figure_a2(order: Sequence[str], m: Matrix, seeds: Sequence[int], metric: str, mode: str) -> str:
    """Mean share of offered value finished, staged or accepted, by return regime."""
    title = {"value_finished": "finished", "value_staged": "staged", "value_accepted": "accepted"}
    chart = Chart(
        x_domain=(-0.5, len(RETURNS) - 0.5),
        y_domain=(0.0, 1.0),
        x_label="Return regime (all families and cuts)",
        y_label=f"Share of offered value {title[metric]}",
        width=420,
        height=300,
    )
    chart.axes(
        list(range(len(RETURNS))), [0, 0.25, 0.5, 0.75, 1.0], x_fmt=lambda v: RETURNS[round(v)]
    )
    k = len(order)
    for i, p in enumerate(order):
        dx = (i - (k - 1) / 2) * 8
        for j, ret in enumerate(RETURNS):
            conds = [c for c in CONDITIONS if c[1].endswith("_" + ret)]
            num = sum(m.value(p, c, metric, seeds).sum() for c in conds)
            den = sum(m.value(p, c, "offered_value", seeds).sum() for c in conds)
            v = num / den if den else float("nan")
            if math.isfinite(v):
                chart.marker(
                    j,
                    v,
                    _series(order, p),
                    dx=dx,
                    title=f"{short_name(p)} {ret}: {v:.3f} {title[metric]}",
                )
    return chart.render(
        f"Figure A2: {title[metric]} share by return regime ({mode}, simulated)",
        f"{len(seeds)} parents; value-weighted over the nine family-cut conditions of each "
        "return regime. Finished, staged and accepted together locate the limit: compute, "
        "forwarding or return capacity.",
    )


def figure_a3(
    order: Sequence[str],
    adaptive: Sequence[str],
    baseline: str,
    scores: Mapping[str, np.ndarray],
    mode: str,
) -> str:
    """Sorted per-parent paired differences on the primary aggregate, lower tail marked."""
    qs = np.linspace(0, 1, 41)
    vals = []
    for p in adaptive:
        vals += list(100 * (scores[p] - scores[baseline]))
    yt = nice_ticks(min(vals + [-2.0]), max(vals + [5.0]), 6)
    chart = Chart(
        x_domain=(0.0, 1.0),
        y_domain=(yt[0], yt[-1]),
        x_label="Parent quantile of the paired difference",
        y_label=f"Primary aggregate minus {short_name(baseline)}, pp",
        width=560,
        height=320,
        margin=(14, 60, 48, 58),
    )
    chart.axes([0, 0.05, 0.25, 0.5, 0.75, 1.0], yt)
    chart.hline(0.0, "0")
    k = len(adaptive)
    for i, p in enumerate(adaptive):
        d = 100 * (scores[p] - scores[baseline])
        for q in qs:
            v = float(np.quantile(d, q))
            chart.marker(
                q,
                v,
                _series(order, p),
                dx=(i - (k - 1) / 2) * 3,
                filled=q > 0.05,
                title=f"{short_name(p)} q{q:.3f}: {v:+.2f} pp",
            )
    return chart.render(
        f"Figure A3: distribution of paired outcomes vs {short_name(baseline)} ({mode}, simulated)",
        f"{len(next(iter(scores.values())))} parents. Quantiles of the per-parent paired "
        "difference on the primary aggregate; hollow markers are the bottom 5%.",
    )


def figure_a3_uncut(
    order: Sequence[str], m: Matrix, seeds: Sequence[int], mode: str
) -> tuple[str, dict]:
    """Ratio of each ample cut condition to its uncut twin condition, per policy, omitting
    parents whose uncut score is zero."""
    qs = np.linspace(0, 1, 21)
    chart = Chart(
        x_domain=(0.0, 1.0),
        y_domain=(0.0, 1.5),
        x_label="Quantile over parents and ample conditions",
        y_label="Split share, cut / uncut",
        width=560,
        height=300,
        margin=(14, 60, 48, 58),
    )
    chart.axes([0, 0.25, 0.5, 0.75, 1.0], [0, 0.5, 1.0, 1.5])
    chart.hline(1.0, "1")
    omitted = {}
    k = len(order)
    for i, p in enumerate(order):
        ratios = []
        zero = 0
        for f, reg in PRIMARY:
            cut = m.value(p, (f, reg), "split_share", seeds)
            unc = m.value(p, (f, reg.replace("_ample", "_uncut")), "split_share", seeds)
            ok = unc > 0
            zero += int((~ok).sum())
            ratios += list(cut[ok] / unc[ok])
        omitted[short_name(p)] = zero
        if not ratios:
            continue
        r = np.array(ratios)
        for q in qs:
            v = float(min(np.quantile(r, q), 1.5))
            chart.marker(
                q,
                v,
                _series(order, p),
                dx=(i - (k - 1) / 2) * 3,
                title=f"{short_name(p)} q{q:.2f}: {v:.3f}",
            )
    svg = chart.render(
        f"Figure A3b: cut versus matched uncut control ({mode}, simulated)",
        "Per parent and ample condition, split share in the cut run over the same policy's "
        "split share in the uncut condition of the same family and cut length; pairs with a "
        "zero uncut score are omitted (counts in the summary). Values above 1.5 are drawn at "
        "1.5.",
    )
    return svg, omitted


# ----------------------------------------------------------------------------- driver


def sample_size_check(
    scores: Mapping[str, np.ndarray], adaptive: Sequence[str], local: str, static: str
) -> dict:
    """Protocol section 2, "Held-out sample size", on development data."""
    alpha = 0.05 / 15
    per = {}
    for p in adaptive:
        sds = [float(np.std(100 * (scores[p] - scores[b]), ddof=1)) * 1.34 for b in (local, static)]
        try:
            n = rule_sample_size(sds, 7.0, 5.0, alpha=alpha, power=0.8, controls=2)
        except ValueError as e:
            n = None
            per[p] = {"planning_sd_pp": sds, "n": None, "error": str(e)}
            continue
        per[p] = {"planning_sd_pp": sds, "n": n}
    best = max(adaptive, key=lambda p: float(scores[p].mean()))
    ni = {}
    for p in adaptive:
        if p == best:
            continue
        sd = float(np.std(100 * (scores[p] - scores[best]), ddof=1)) * 1.34
        ni[p] = {
            "planning_sd_pp": sd,
            "n": paired_sample_size(max(sd, 1e-9), 2.0, alpha=alpha, power=0.8),
        }
    ns = [v["n"] for v in per.values() if v["n"] is not None]
    req = max(ns) if ns else None
    return {
        "label": "development variance check (simulated); planning SD = 1.34 x pilot SD",
        "assumed_true_effect_pp": 7.0,
        "margin_pp": 5.0,
        "power": 0.8,
        "alpha": alpha,
        "controls": 2,
        "per_policy": per,
        "required_parents": req,
        "noninferiority_2pp_vs_best": {"best": best, "per_policy": ni},
        "allocation": 1024,
        "underpowered": None if req is None else req > 1024,
    }


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def cost_from_manifest(run_manifest: Mapping | None, rows: int) -> dict | None:
    if not run_manifest:
        return None
    t = run_manifest.get("throughput_measured", {})
    wall, runs, workers = (
        t.get("wall_s"),
        run_manifest.get("engine_runs"),
        run_manifest.get("workers"),
    )
    if not wall or not runs:
        return None
    return {
        "label": "measured (this machine, this commit)",
        "wall_s": wall,
        "workers": workers,
        "engine_runs": runs,
        "rows": rows,
        "worker_seconds_per_engine_run": wall * workers / runs,
        "worker_seconds_per_scored_row": wall * workers / max(rows, 1),
    }


def analyse(
    rows: list[dict],
    rstar_doc: Mapping,
    manifest: Mapping,
    reg: Mapping,
    *,
    parents: list[dict] | None = None,
    run_manifest: Mapping | None = None,
    expect: str | None = None,
    n_resamples: int | None = None,
) -> dict:
    """Everything the report needs, as plain data plus SVG strings."""
    an = manifest["analysis"]
    R = int(n_resamples or an["bootstrap_resamples"])
    seed = int(an["bootstrap_seed"])
    k = int(an["pairwise_comparisons"])
    conf = 1 - float(an["familywise_alpha"]) / k
    ra = rstar_doc["resource_aware"]
    order = protocol_order(manifest, ra)
    rstar = rstar_doc["rstar"]
    local = next(p["spec"] for p in manifest["policy"] if p.get("control") == "local")
    static = next(p["spec"] for p in manifest["policy"] if p.get("control") == "static")
    adaptive = [p for p in order if p not in (local, static)]

    seeds_present = sorted({int(r["seed"]) for r in rows if r["policy"] in order})
    mode = mode_of(seeds_present, reg)
    if expect and {"dev": DEVELOPMENT, "eval": EVALUATION}[expect] != mode:
        raise ValueError(f"expected {expect} seeds, found {mode} ({len(seeds_present)} parents)")
    if mode == EVALUATION:
        ns = next(e for e in reg["namespace"] if e["name"] == "split_eval")
        planned = list(range(int(ns["start"]), int(ns["stop"])))
    elif mode == DEVELOPMENT:
        ns = next(e for e in reg["namespace"] if e["name"] == "split_dev")
        planned = list(range(int(ns["start"]), int(ns["stop"])))
    else:
        planned = seeds_present
    m = build_matrix(rows, order, planned)
    seeds = list(m.complete_seeds)
    if len(seeds) < 2:
        raise ValueError("fewer than two complete parents; nothing to analyse")
    complete = not m.missing
    status = (
        "pilot (incomplete parent matrix)"
        if not complete
        else {DEVELOPMENT: "development", EVALUATION: "confirmatory", OTHER: "other seeds"}[mode]
    )
    confirmatory = mode == EVALUATION and complete

    scores = {p: primary_scores(m, p, seeds) for p in order}
    means = {p: float(scores[p].mean()) for p in order}
    viols = {p: violations(m, p, seeds) for p in order}
    agg, agg95 = pairwise_levels(scores, order, R, seed, (conf, 0.95))
    rule = qualification(
        agg,
        means,
        viols,
        adaptive,
        local,
        static,
        float(an["improvement_pp"]),
        float(an["noninferiority_pp"]),
    )
    cdiffs = condition_diffs(m, order, seeds, [local, static, rstar], R, seed)
    table = table_a1(m, order, seeds, rstar, local, static, agg, cdiffs)
    fig_uncut, omitted = figure_a3_uncut(order, m, seeds, mode)
    figures = {
        "fig_a1_vs_local.svg": figure_a1(order, adaptive, local, cdiffs, agg, m, seeds, mode),
        "fig_a1_vs_static.svg": figure_a1(order, adaptive, static, cdiffs, agg, m, seeds, mode),
        "fig_a2_finished.svg": figure_a2(order, m, seeds, "value_finished", mode),
        "fig_a2_staged.svg": figure_a2(order, m, seeds, "value_staged", mode),
        "fig_a2_accepted.svg": figure_a2(order, m, seeds, "value_accepted", mode),
        "fig_a3_vs_static.svg": figure_a3(order, adaptive, static, scores, mode),
        "fig_a3_vs_local.svg": figure_a3(order, adaptive, local, scores, mode),
        "fig_a3_uncut.svg": fig_uncut,
    }
    if confirmatory:
        verdict = (
            "QUALIFYING: " + ", ".join(short_name(p) for p in rule["qualifying"])
            if rule["qualifying"]
            else "NO adaptive rule qualifies; the primary hypothesis is not supported"
        )
    elif mode == DEVELOPMENT:
        verdict = (
            "DEVELOPMENT: no confirmatory verdict. The rule checks below are in-sample "
            "development diagnostics (the resource-aware rule was tuned on these parents)."
        )
    else:
        verdict = f"NO VERDICT: status {status}."
    traces = select_traces(m, seeds, rstar, local, static)
    out = {
        "schema": "oal.program.a.analysis/1",
        "protocol": "OAL-CPU-01",
        "evidence": "simulated",
        "mode": mode,
        "status": status,
        "confirmatory": confirmatory,
        "verdict": verdict,
        "parents_planned": len(planned),
        "parents_complete": len(seeds),
        "missing_cells": len(m.missing),
        "missing_examples": [list(x) for x in m.missing[:20]],
        "duplicate_rows": m.duplicates,
        "policies": [{"spec": p, "name": short_name(p)} for p in order],
        "rstar": rstar,
        "bootstrap": {"resamples": R, "seed": seed, "generator": "PCG64", "confidence": conf},
        "means": {short_name(p): means[p] for p in order},
        "hard_violations": {short_name(p): viols[p] for p in order},
        "pairwise_adjusted": [d.as_dict() for d in agg.values()],
        "pairwise_marginal95_descriptive": [d.as_dict() for d in agg95.values()],
        "qualification": rule,
        "uncut_zero_omitted": omitted,
        "traces": traces,
        "cost": cost_from_manifest(run_manifest, len(rows)),
    }
    if mode == DEVELOPMENT:
        out["sample_size"] = sample_size_check(scores, adaptive, local, static)
    if parents is not None:
        out["role_frequencies"] = role_frequencies(parents)
    return {"summary": out, "table": table, "figures": figures, "order": order}


def select_traces(m: Matrix, seeds: Sequence[int], rstar: str, local: str, static: str) -> dict:
    """The first parent in seed order (conditions in primary order) where R* beats both
    controls (success) and where it falls below either (failure)."""
    found: dict[str, dict | None] = {"success": None, "failure": None}
    for s in sorted(seeds):
        for c in PRIMARY:
            r = m.rows[(rstar, c[0], c[1], s)]["split_share"]
            lo = m.rows[(local, c[0], c[1], s)]["split_share"]
            st = m.rows[(static, c[0], c[1], s)]["split_share"]
            cat = "success" if r > lo and r > st else "failure" if r < lo or r < st else None
            if cat and found[cat] is None:
                found[cat] = {
                    "seed": s,
                    "family": c[0],
                    "regime": c[1],
                    "rstar": r,
                    "local_only": lo,
                    "static_split": st,
                }
        if all(found.values()):
            break
    return found


def render_html(result: Mapping, title: str) -> str:
    s = result["summary"]
    order = result["order"]
    legend = "".join(
        f"<li>{legend_swatch(i)}<span>{escape(short_name(p))}</span></li>"
        for i, p in enumerate(order)
    )
    banner = (
        f"<p class=notes><strong>{escape(s['status'].upper())}.</strong> {escape(s['verdict'])}"
        "</p><p class=notes>Evidence: simulated (engine episodes under the declared synthetic "
        "A1-A3 scenario families). Cost figures, where shown, are measured on the machine that "
        "ran the sweep.</p>"
    )
    rule_rows = "".join(
        f"<tr><td>{escape(short_name(p))}</td><td>{c['gain_vs_local_pp']:+.2f}</td>"
        f"<td>{c['gain_vs_static_pp']:+.2f}</td><td>{c['lower_vs_local_pp']:+.2f}</td>"
        f"<td>{c['lower_vs_static_pp']:+.2f}</td><td>{c['hard_violations']}</td>"
        f"<td>{escape(_fmt(c['lower_vs_best_pp'], 2))}</td>"
        f"<td>{'yes' if p in s['qualification']['qualifying'] else 'no'}</td></tr>"
        for p, c in s["qualification"]["checks"].items()
    )
    figs = "".join(f"<figure>{svg}</figure>" for svg in result["figures"].values())
    md_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{escape(_pp(r[c]) if c.endswith('_pp') else _fmt(r[c], 3))}</td>"
            for c in TABLE_COLUMNS
        )
        + "</tr>"
        for r in result["table"]
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{CSS}</style></head><body><main>"
        f"<header><h1>{escape(title)}</h1>{banner}"
        f"<p class=muted>{s['parents_complete']} complete parents of {s['parents_planned']} "
        f"planned; bootstrap {s['bootstrap']['resamples']:,} resamples of whole parents, "
        f"PCG64 seed {s['bootstrap']['seed']}; adjusted confidence "
        f"{s['bootstrap']['confidence']:.5f}.</p><ul class=legend>{legend}</ul></header>"
        "<section><h2>Four-part qualification rule</h2>"
        "<table><thead><tr><th>policy</th><th>gain vs local</th><th>gain vs static</th>"
        "<th>adj. lower vs local</th><th>adj. lower vs static</th><th>violations</th>"
        "<th>adj. lower vs best eligible</th><th>qualifies</th></tr></thead>"
        f"<tbody>{rule_rows}</tbody></table></section>"
        f"<section><h2>Figures</h2>{figs}</section>"
        "<section><h2>Table A1</h2><div class=scroll><table><thead><tr>"
        + "".join(f"<th>{escape(c)}</th>" for c in TABLE_COLUMNS)
        + f"</tr></thead><tbody>{md_rows}</tbody></table></div></section>"
        "</main></body></html>\n"
    )


def write_outputs(result: Mapping, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table_a1.csv").write_text(table_csv(result["table"]))
    (out_dir / "table_a1.md").write_text(table_markdown(result["table"]))
    (out_dir / "table_a1_aggregate.md").write_text(
        table_markdown(result["table"], aggregate_only=True)
    )
    for name, svg in result["figures"].items():
        (out_dir / name).write_text(svg + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, sort_keys=False, default=str) + "\n"
    )
    (out_dir / "a_report.html").write_text(render_html(result, title))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="grid and R* on development parents")
    t.add_argument("--rows", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--policies", type=Path, default=POLICY_MANIFEST)
    a = sub.add_parser("analyse", help="Table A1, Figures A1-A3 and the decision rule")
    a.add_argument("--rows", type=Path, required=True)
    a.add_argument("--rstar", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--parents", type=Path)
    a.add_argument("--run-manifest", type=Path)
    a.add_argument("--expect", choices=("dev", "eval"))
    a.add_argument("--policies", type=Path, default=POLICY_MANIFEST)
    a.add_argument("--resamples", type=int, help="override (tests only)")
    sp = sub.add_parser("specs", help="the comma-separated policy list a sweep runs")
    sp.add_argument("--mode", choices=("dev", "eval"), required=True)
    sp.add_argument("--rstar", type=Path, help="frozen choice (eval)")
    sp.add_argument("--policies", type=Path, default=POLICY_MANIFEST)
    args = ap.parse_args(argv)
    manifest = load_policies(args.policies)
    if args.cmd == "specs":
        if args.mode == "dev":
            specs = fixed_specs(manifest) + [g[2] for g in grid_specs(manifest)]
        else:
            if not args.rstar or not args.rstar.exists():
                print("a_rules specs: eval needs the frozen rstar.json", file=sys.stderr)
                return 2
            specs = protocol_order(manifest, json.loads(args.rstar.read_text())["resource_aware"])
        print(",".join(specs))
        return 0
    reg = seedreg.load()
    rows = load_rows(args.rows)
    if args.cmd == "tune":
        seeds = sorted({int(r["seed"]) for r in rows})
        if mode_of(seeds, reg) != DEVELOPMENT:
            print("a_rules tune: refusing; tuning reads split_dev parents only", file=sys.stderr)
            return 2
        doc = tune(rows, manifest, seeds)
        doc["rows_sha256"] = _digest(args.rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"resource-aware: {short_name(doc['resource_aware'])}; R* = {doc['rstar_name']}")
        for g in doc["grid"]:
            print(
                f"  E{g['energy_multiplier']} T{g['thermal_multiplier']}: mean split share "
                f"{g['mean_split_share']:.4f}, violations {g['hard_violations']}"
            )
        return 0
    rstar_doc = json.loads(args.rstar.read_text())
    parents = load_rows(args.parents) if args.parents else None
    run_manifest = json.loads(args.run_manifest.read_text()) if args.run_manifest else None
    try:
        result = analyse(
            rows,
            rstar_doc,
            manifest,
            reg,
            parents=parents,
            run_manifest=run_manifest,
            expect=args.expect,
            n_resamples=args.resamples,
        )
    except ValueError as e:
        print(f"a_rules analyse: {e}", file=sys.stderr)
        return 2
    s = result["summary"]
    s.update(analysis_binding(args.rows))  # rows digest, freeze fingerprint, code digest
    title = f"Experiment A: rule policies during a split ({s['mode']}, simulated)"
    write_outputs(result, args.out, title)
    print(f"status: {s['status']}; {s['verdict']}")
    print(table_markdown(result["table"], aggregate_only=True), end="")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
