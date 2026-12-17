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
evaluation namespace that passes every gate of A's verdict boundary (docs/amendments.md,
"Conditions for not-available verdicts"; :func:`verdict_gates`): G1 matched draws and distinct
parents, the impossible floor, the complete development matrix the frozen choice came from,
the frozen choice cross-checked against the rows, one build that the program freeze record
holds, the frozen evaluation family manifests, and the underpowered declaration made from the
development sizing before opening. Each gate's result is written to the summary; a failed gate
makes the run invalid and one that could not be evaluated withholds the confirmatory label.
Development seeds are labelled development; an incomplete matrix is reported as a pilot and
its incomplete parents are excluded from inference. Every outcome
number is simulated (engine episodes under declared synthetic scenarios); cost numbers read
from the sweep's run manifest are measured on the machine that ran it.

    python -m oal.program.a_rules tune --rows ROWS.jsonl --out rstar.json
    python -m oal.program.a_rules analyse --rows ROWS.jsonl --rstar rstar.json --out DIR \\
        [--parents PARENTS.jsonl] [--run-manifest ROWS.jsonl.run.json] [--expect dev|eval] \\
        [--freeze runs/program/freeze.json]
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
from . import freeze as freezemod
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


def control_specs(manifest: Mapping) -> tuple[str, str]:
    """The local-only and static-placement controls of the policy manifest."""
    local = next(p["spec"] for p in manifest["policy"] if p.get("control") == "local")
    static = next(p["spec"] for p in manifest["policy"] if p.get("control") == "static")
    return local, static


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


def violations(
    m: Matrix, policy: str, seeds: Sequence[int], conds: Sequence[tuple[str, str]] = CONDITIONS
) -> int:
    return int(sum(m.value(policy, c, "hard_violations", seeds).sum() for c in conds))


def canonical_specs(rows: Iterable[dict], specs: Sequence[str], revision: str) -> dict[str, str]:
    """The full spec, every knob spelled out, that the engine ran for each policy.

    Read from the rows' ``policy_revision`` (``<rules revision>:<canonical spec>``), which the
    sweep writes from the rule registry itself. Refuses rows of another rules revision than the
    policy manifest names, and a policy whose rows disagree.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["policy"] in specs:
            seen[r["policy"]].add(str(r.get("policy_revision") or ""))
    out = {}
    for p in specs:
        revs = seen.get(p, set())
        if len(revs) != 1:
            raise ValueError(f"policy {p}: expected one policy_revision in the rows, found {revs}")
        rev = next(iter(revs))
        head, _, canon = rev.partition(":")
        if head != revision or not canon:
            raise ValueError(
                f"policy {p}: rows ran rules revision `{rev}`, the policy manifest names "
                f"`{revision}`; rerun the sweep with the matching build"
            )
        out[p] = canon
    return out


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
    canon = canonical_specs(
        rows, all_specs, str(manifest.get("rules_revision") or "unnamed in a_policies.toml")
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
                "canonical": canon[spec],
                # The selection filter reads the nine primary conditions it scores; violations
                # over all 36 conditions are reported beside it.
                "hard_violations": violations(m, spec, seeds, PRIMARY),
                "hard_violations_all_conditions": violations(m, spec, seeds),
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
    scores = {p: primary_scores(m, p, seeds) for p in contenders}
    means = {p: float(scores[p].mean()) for p in contenders}
    top = max(means.values())
    rstar = next(p for p in contenders if means[p] == top)
    local, static = control_specs(manifest)
    adaptive = [p for p in contenders if p not in (local, static)]
    return {
        "schema": "oal.program.a.rstar/1",
        "protocol": "OAL-CPU-01",
        "evidence": "simulated",
        "rules_revision": manifest["rules_revision"],
        "seeds": {"namespace": "split_dev", "count": len(seeds), "list": list(seeds)},
        "selection_rule": (
            "resource-aware: highest mean split share on the nine ample conditions (weight "
            "1/9) subject to zero hard violations on those conditions, ties by lower total "
            "penalty then lexicographic (energy, thermal); R*: highest mean among the six "
            "contenders, exact ties in protocol order"
        ),
        "grid": grid_out,
        "resource_aware": best["spec"],
        "resource_aware_canonical": canon[best["spec"]],
        "contenders": [
            {
                "spec": p,
                "canonical": canon[p],
                "name": short_name(p),
                "mean_split_share": means[p],
            }
            for p in contenders
        ],
        # The frozen R*: the full spec, rule name and every parameter, as the engine ran it.
        # Experiments B, C and E read this key and nothing else.
        "rstar": canon[rstar],
        # The same rule as spelled in the policy manifest, which keys the A rows.
        "rstar_as_run": rstar,
        "rstar_name": short_name(rstar),
        "in_sample_note": (
            "Development means are in-sample for the tuned resource-aware rule and optimistic."
        ),
        # The held-out sizing check (section 2), frozen with the choice so each decision's
        # underpowered flag is declared before the evaluation parents are opened.
        "sample_size": sample_size_check(scores, adaptive, local, static),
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
    "finished_share",
    "staged_share",
    "staged_by_deadline_share",
    "accepted_share",
    "accepted_staged_after_cut_share",
)

# Figure A2's funnel (protocol amendment 5): value of J per stage, linked by attempt, each job
# counted once per stage. ``value_accepted`` is the split value. ``on_time_value`` (all on-time
# value of J, wherever and whenever computed) is shown separately, never as a funnel stage.
FUNNEL = (
    ("value_finished", "finished", "finished_share"),
    ("value_staged", "staged by the cut end", "staged_share"),
    ("value_staged_by_deadline", "staged by the deadline", "staged_by_deadline_share"),
    ("value_accepted", "accepted (split value)", "accepted_share"),
)
# The heading of each Figure A2 plot: the stage it shows, in plain words.
A2_HEADING = {
    "value_finished": "Finished on the island inside the cut",
    "value_staged": "Staged for return by the cut end",
    "value_staged_by_deadline": "Staged for return by the deadline",
    "value_accepted": "Accepted: credited on time (split value)",
    "on_time_value": "All on-time credit (not a funnel stage)",
}
# The heading of each Figure A3 plot: the baseline subtracted, in plain words.
A3_BASELINE = {"static_split": "static placement", "local_only": "local-only"}
FUNNEL_REQUIRED = (
    "value_finished",
    "value_staged",
    "value_staged_by_deadline",
    "value_accepted",
    "value_accepted_staged_after_cut",
    "on_time_value",
    "offered_value",
)


def with_funnel_shares(rows: Iterable[dict]) -> list[dict]:
    """Copies of the rows with each funnel stage as a share of the offered value of J.

    Refuses rows written before the attempt-linked funnel: their ``value_staged`` counted only
    results queued straight to ground and their ``value_accepted`` every on-time credit.
    """
    out = []
    for r in rows:
        missing = [c for c in FUNNEL_REQUIRED if c not in r]
        if missing:
            raise ValueError(
                f"row {r.get('policy')}/{r.get('scenario_family')}/{r.get('regime')}/"
                f"{r.get('seed')} lacks {missing}: it predates the attempt-linked funnel "
                "(protocol amendment 5); rerun the sweep into a fresh output"
            )
        off = float(r["offered_value"] or 0)
        x = dict(r)
        for col, _, share in FUNNEL:
            x[share] = float(r[col]) / off if off else 0.0
        x["accepted_staged_after_cut_share"] = (
            float(r["value_accepted_staged_after_cut"]) / off if off else 0.0
        )
        out.append(x)
    return out


def funnel_check(m: Matrix, order: Sequence[str], seeds: Sequence[int]) -> dict:
    """Checks accepted within staged within finished for every rule, family and regime.

    Staged by the cut end nests when no accepted result was first staged after the cut end
    (``value_accepted_staged_after_cut`` is zero, an exact set check made by the scorer).
    Staging through the deadline nests whenever the scorer is right; it is checked on values.
    Cells where staging by the cut end does not nest are listed; the credit is never reduced.
    """
    cells = []
    late_rows = 0
    late_value = 0.0
    bad_deadline = []
    for p in order:
        for c in CONDITIONS:
            for s in seeds:
                r = m.rows[(p, c[0], c[1], s)]
                fin, st, sd = r["value_finished"], r["value_staged"], r["value_staged_by_deadline"]
                acc, late = r["value_accepted"], r["value_accepted_staged_after_cut"]
                if not (acc <= sd <= fin and st <= sd):
                    bad_deadline.append([short_name(p), condition_label(c), s])
                if late > 0:
                    late_rows += 1
                    late_value += late
                    cells.append([short_name(p), condition_label(c), s, late])
    return {
        "label": "funnel nesting check (simulated), accepted within staged within finished",
        "nested_by_cut_end": late_rows == 0,
        "nested_through_deadline": not bad_deadline,
        "rows_checked": len(order) * len(CONDITIONS) * len(seeds),
        "rows_accepted_staged_after_cut": late_rows,
        "value_accepted_staged_after_cut": late_value,
        "examples_accepted_staged_after_cut": cells[:20],
        "rows_not_nested_through_deadline": bad_deadline[:20],
    }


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
                **{
                    share: float(primary_scores(m, p, seeds, share).mean())
                    for share in (
                        "finished_share",
                        "staged_share",
                        "staged_by_deadline_share",
                        "accepted_share",
                        "accepted_staged_after_cut_share",
                    )
                },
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
                    **{
                        share: float(m.value(p, c, share, seeds).mean())
                        for share in (
                            "finished_share",
                            "staged_share",
                            "staged_by_deadline_share",
                            "accepted_share",
                            "accepted_staged_after_cut_share",
                        )
                    },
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
        "finished_share",
        "staged_share",
        "staged_by_deadline_share",
        "accepted_share",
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


def figure_a2(
    order: Sequence[str],
    m: Matrix,
    seeds: Sequence[int],
    metric: str,
    mode: str,
    check: Mapping | None = None,
) -> str:
    """Mean share of offered value at one funnel stage (or on time), by return regime. The
    stage is the heading above the plot; the axis title is the same short one on every stage,
    so it fits the plot height."""
    title = {c: t for c, t, _ in FUNNEL}
    title["on_time_value"] = "credited on time, all (not a funnel stage)"
    chart = Chart(
        x_domain=(-0.5, len(RETURNS) - 0.5),
        y_domain=(0.0, 1.0),
        x_label="Return regime (all families and cuts)",
        y_label="Share of offered value",
        width=420,
        height=318,
        margin=(32, 18, 48, 54),
    )
    chart.heading(A2_HEADING[metric])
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
    note = (
        "Stages are linked by attempt and count each job of J once: finished on one island "
        "node inside the cut; staged when such a result is held at, queued or forwarded to "
        "the node or relay that carries it off the island; accepted when its on-time ground "
        "credit is from such an attempt (the split value)."
    )
    if metric == "on_time_value":
        note = (
            "All on-time credit of J wherever and whenever computed. Not a funnel stage: it "
            "includes work done after the cut."
        )
    elif check is not None and metric == "value_staged" and not check["nested_by_cut_end"]:
        note += (
            f" NOT NESTED: in {check['rows_accepted_staged_after_cut']} rows, accepted results "
            f"worth {check['value_accepted_staged_after_cut']:g} were first staged after the "
            "cut end and still earned credit; read the funnel through staging by the deadline."
        )
    elif metric == "value_staged_by_deadline" and check is not None:
        note += (
            " Staging through the deadline: "
            + ("nests" if check["nested_through_deadline"] else "DOES NOT NEST")
            + " (verified from events)."
        )
    return chart.render(
        f"Figure A2: {title[metric]} share by return regime ({mode}, simulated)",
        f"{len(seeds):,} parents; pooled by job value over the nine family-cut conditions of "
        "each return regime, so long cuts count more: not comparable with the equal-weight "
        "shares of Table A1. " + note,
    )


def figure_a3(
    order: Sequence[str],
    adaptive: Sequence[str],
    baseline: str,
    scores: Mapping[str, np.ndarray],
    mode: str,
) -> str:
    """Sorted per-parent paired differences on the primary aggregate against ``baseline``, one
    line per policy in its series colour and dash pattern (so the lines stay apart without
    colour), with the bottom 5% of parents shaded. The baseline is the heading above the plot;
    the report names the lines in a legend of line samples."""
    qs = np.linspace(0, 1, 101)
    vals = []
    for p in adaptive:
        vals += list(100 * (scores[p] - scores[baseline]))
    yt = nice_ticks(min(vals + [-2.0]), max(vals + [5.0]), 6)
    chart = Chart(
        x_domain=(0.0, 1.0),
        y_domain=(yt[0], yt[-1]),
        x_label="Parent quantile of the difference",
        y_label="Difference, points",
        width=420,
        height=320,
        margin=(32, 30, 48, 58),
    )
    chart.heading(f"Against {A3_BASELINE.get(short_name(baseline), short_name(baseline))}")
    x0, x5 = chart.sx(0.0), chart.sx(0.05)
    chart.layers.append(
        f'<g class="band"><title>bottom 5% of parents</title><rect x="{x0:.1f}" '
        f'y="{chart.top}" width="{x5 - x0:.1f}" height="{chart.plot_h:.1f}"/></g>'
    )
    chart.axes([0, 0.25, 0.5, 0.75, 1.0], yt)
    chart.hline(0.0, "0")
    for p in adaptive:
        d = 100 * (scores[p] - scores[baseline])
        pts = [(float(q), float(np.quantile(d, q))) for q in qs]
        chart.polyline(
            pts,
            _series(order, p),
            f"{short_name(p)} minus {short_name(baseline)}: 5th percentile "
            f"{float(np.quantile(d, 0.05)):+.2f} points, median "
            f"{float(np.quantile(d, 0.5)):+.2f} points",
        )
    return chart.render(
        f"Figure A3: distribution of paired outcomes vs {short_name(baseline)} ({mode}, simulated)",
        f"{len(next(iter(scores.values()))):,} parents. Quantiles of the per-parent paired "
        "difference on the primary aggregate, one line per policy; the shaded band is the "
        "bottom 5% of parents.",
    )


def uncut_ratios(order: Sequence[str], m: Matrix, seeds: Sequence[int]) -> dict[str, dict]:
    """The uncut comparison of Figure A3 as numbers, per policy: over (parent, ample
    condition) pairs, the ratio of the cut split share to the same policy's split share in the
    uncut condition of the same family and cut length. Pairs with a zero uncut share are
    omitted and counted. Reports the pairs kept, the share below 1, the 5th percentile and the
    median of the ratio."""
    out = {}
    for p in order:
        ratios = []
        zero = 0
        for f, reg in PRIMARY:
            cut = m.value(p, (f, reg), "split_share", seeds)
            unc = m.value(p, (f, reg.replace("_ample", "_uncut")), "split_share", seeds)
            ok = unc > 0
            zero += int((~ok).sum())
            ratios += list(cut[ok] / unc[ok])
        r = np.array(ratios, dtype=float)
        out[short_name(p)] = {
            "pairs": len(r),
            "omitted": zero,
            "below_1": float(np.mean(r < 1)) if len(r) else None,
            "p5": float(np.quantile(r, 0.05)) if len(r) else None,
            "median": float(np.quantile(r, 0.5)) if len(r) else None,
        }
    return out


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
    """Protocol section 2, "Held-out sample size", on development data. Refused (ValueError)
    with fewer than two parents: the standard deviation of one difference is undefined."""
    n_parents = min(len(v) for v in scores.values())
    if n_parents < 2:
        raise ValueError(
            f"the development sizing needs at least two parents; this run has {n_parents}"
        )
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
        per[p] = {"planning_sd_pp": sds, "n": n, "underpowered": n > 1024}
    best = max(adaptive, key=lambda p: float(scores[p].mean()))
    ni = {}
    for p in adaptive:
        if p == best:
            continue
        sd = float(np.std(100 * (scores[p] - scores[best]), ddof=1)) * 1.34
        n = paired_sample_size(max(sd, 1e-9), 2.0, alpha=alpha, power=0.8)
        ni[p] = {"planning_sd_pp": sd, "n": n, "underpowered": n > 1024}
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
        "noninferiority_2pp_vs_best": {
            "best": best,
            "per_policy": ni,
            "underpowered": [p for p, v in ni.items() if v["underpowered"]],
        },
        "allocation": 1024,
        # The improvement decision; each noninferiority decision carries its own flag above.
        "underpowered": None if req is None else req > 1024,
    }


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def cost_from_manifest(run_manifest: Mapping | None, rows: int) -> dict | None:
    """Measured cost. With an invocation history (a resumed sweep), worker seconds, engine
    runs and rows are summed over the finished invocations, so each row is costed once."""
    if not run_manifest:
        return None
    done = [
        i
        for i in run_manifest.get("invocations") or []
        if i.get("stop_utc") and i.get("wall_s") is not None and i.get("engine_runs")
    ]
    if done:
        ws = sum(float(i["wall_s"]) * int(i["workers"]) for i in done)
        runs = sum(int(i["engine_runs"]) for i in done)
        written = sum(int(i.get("rows_written") or 0) for i in done)
        return {
            "label": "measured (this machine, this commit)",
            "invocations": len(done),
            "worker_seconds": ws,
            "engine_runs": runs,
            "rows": written,
            "worker_seconds_per_engine_run": ws / runs,
            "worker_seconds_per_scored_row": ws / max(written, 1),
        }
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


# ----------------------------------------------------------------------------- verdict gates

PASS, FAIL, UNCHECKED = "pass", "fail", "not evaluated"
FAMILY_FILE = {f: f.replace("_", "-") + ".toml" for f in FAMILIES}
FAMILY_DIRS = {
    DEVELOPMENT: "scenarios/families/prereg-a",
    EVALUATION: "scenarios/families/prereg-a/eval",
}


def _gate(name: str, status: str, detail: str, **extra) -> dict:
    return {"gate": name, "status": status, "detail": detail, **extra}


def _first(xs: Iterable, n: int = 3) -> list:
    return [list(x) if isinstance(x, tuple) else x for x in list(xs)[:n]]


def gate_matched_draws(m: Matrix, order: Sequence[str], seeds: Sequence[int]) -> dict:
    """G1: changing the policy preserves the exogenous draws. Every (family, regime, parent)
    unit has one ``exogenous_digest`` across the six policies."""
    name = "g1_matched_draws"
    missing, broken = [], []
    for s in seeds:
        for f, reg in CONDITIONS:
            ds = {m.rows[(p, f, reg, s)].get("exogenous_digest") for p in order}
            if None in ds or "" in ds:
                missing.append((f, reg, s))
            elif len(ds) != 1:
                broken.append((f, reg, s))
    if broken:
        return _gate(
            name,
            FAIL,
            f"{len(broken)} units whose policies saw different exogenous draws",
            examples=_first(broken),
        )
    if missing:
        return _gate(
            name,
            UNCHECKED,
            f"{len(missing)} units with rows lacking an exogenous digest",
            examples=_first(missing),
        )
    return _gate(name, PASS, f"{len(seeds) * len(CONDITIONS)} units, one exogenous digest each")


def gate_distinct_parents(m: Matrix, order: Sequence[str], seeds: Sequence[int]) -> dict:
    """G1: different parents produce different resolved scenarios: within each condition no
    two parents share an exogenous digest."""
    name = "g1_distinct_parents"
    p0 = order[0]
    same = []
    for f, reg in CONDITIONS:
        ds = [m.rows[(p0, f, reg, s)].get("exogenous_digest") for s in seeds]
        if any(d in (None, "") for d in ds):
            return _gate(name, UNCHECKED, "rows lack an exogenous digest")
        dup = [d for d, n in Counter(ds).items() if n > 1]
        if dup:
            same.append((f, reg, len(dup)))
    if same:
        return _gate(
            name,
            FAIL,
            f"{len(same)} conditions where parents share their exogenous draws",
            examples=_first(same),
        )
    return _gate(name, PASS, f"{len(seeds)} parents, distinct exogenous draws in every condition")


def gate_impossible_floor(m: Matrix, order: Sequence[str], seeds: Sequence[int]) -> dict:
    """The scoring floor: no policy delivers any split share where the return cannot carry one
    result (amendment 11: impossible is a scoring floor only)."""
    name = "impossible_floor"
    impossible = [c for c in CONDITIONS if c[1].endswith("_impossible")]
    above = [
        (p, f, reg, s)
        for p in order
        for f, reg in impossible
        for s in seeds
        if float(m.rows[(p, f, reg, s)].get("split_share") or 0.0) != 0.0
    ]
    n = len(order) * len(impossible) * len(seeds)
    if above:
        return _gate(
            name,
            FAIL,
            f"{len(above)} of {n} impossible-return rows have a nonzero split share",
            examples=_first(above),
        )
    return _gate(name, PASS, f"split share exactly 0 in all {n} impossible-return rows")


def gate_development_matrix(rstar_doc: Mapping, reg: Mapping) -> dict:
    """The frozen choice was made on the complete fixed development matrix."""
    name = "development_matrix"
    sd = rstar_doc.get("seeds")
    if not isinstance(sd, Mapping) or "list" not in sd:
        return _gate(name, UNCHECKED, "the frozen rule file records no development parents")
    ns = next(e for e in reg["namespace"] if e["name"] == "split_dev")
    want = list(range(int(ns["start"]), int(ns["stop"])))
    if sd.get("namespace") != "split_dev" or [int(x) for x in sd["list"]] != want:
        return _gate(
            name,
            FAIL,
            f"the frozen choice used {len(sd['list'])} parents of {sd.get('namespace')}, not the "
            f"{len(want)} of split_dev",
        )
    return _gate(name, PASS, f"tuned on all {len(want)} split_dev parents")


def gate_frozen_choice(
    rows: Iterable[dict], order: Sequence[str], rstar_doc: Mapping, manifest: Mapping
) -> dict:
    """The rows ran the frozen rules revision and exactly the frozen six contenders, as the
    engine spelled them when the choice was frozen."""
    name = "frozen_choice"
    contenders = rstar_doc.get("contenders")
    rev = rstar_doc.get("rules_revision")
    if not contenders or not rev:
        return _gate(name, UNCHECKED, "the frozen rule file has no contenders or rules revision")
    if rev != manifest.get("rules_revision"):
        return _gate(
            name,
            FAIL,
            f"frozen rules revision {rev} differs from the policy manifest's "
            f"{manifest.get('rules_revision')}",
        )
    frozen = {c["spec"]: c.get("canonical") for c in contenders}
    if list(frozen) != list(order):
        return _gate(name, FAIL, f"frozen contenders {list(frozen)} are not the six run {order}")
    try:
        ran = canonical_specs(rows, order, str(rev))
    except ValueError as e:
        return _gate(name, FAIL, str(e))
    differ = [p for p in order if ran[p] != frozen[p]]
    if differ:
        return _gate(
            name,
            FAIL,
            f"the rows ran {len(differ)} policies other than as frozen",
            examples=[{"policy": p, "ran": ran[p], "frozen": frozen[p]} for p in differ[:3]],
        )
    rstar = rstar_doc.get("rstar_as_run")
    if rstar_doc.get("rstar") != frozen.get(rstar):
        return _gate(name, FAIL, f"frozen R* {rstar_doc.get('rstar')} is not {rstar} as run")
    return _gate(name, PASS, f"rules revision {rev}; six contenders as frozen")


def gate_one_build(
    rows: Sequence[dict],
    order: Sequence[str],
    mode: str,
    freeze: Mapping | None,
    binding: Mapping | None,
) -> dict:
    """One build wrote every row, and it is the build the program freeze record holds: the
    rows' ``binary_sha256`` (the SHA-256 of the ``oal`` executable) equals the record's
    ``binaries_sha256.oal``. Held-out rows need an evaluation freeze of a clean tree, and the
    run directory bound to that record."""
    name = "one_build"
    builds = {r.get("binary_sha256") for r in rows if r["policy"] in order}
    if None in builds or "" in builds:
        return _gate(name, UNCHECKED, "rows without binary_sha256 (written before build identity)")
    if len(builds) != 1:
        return _gate(name, FAIL, f"mixed provenance: {len(builds)} builds wrote the rows")
    fps: dict[tuple[str, str], set] = defaultdict(set)
    for r in rows:
        if r["policy"] in order:
            fps[(r["scenario_family"], r["policy"])].add(r.get("run_fingerprint"))
    mixed = [k for k, v in fps.items() if len(v) != 1 or None in v]
    if mixed:
        return _gate(
            name,
            FAIL,
            f"mixed provenance: {len(mixed)} family-policy pairs with several run fingerprints",
            examples=_first(mixed),
        )
    (build,) = builds
    if freeze is None:
        return _gate(name, UNCHECKED, "no program freeze record given", binary_sha256=build)
    held = (freeze.get("binaries_sha256") or {}).get("oal")
    if held != build:
        return _gate(
            name,
            FAIL,
            f"the rows' build {build[:16]} is not the frozen build {str(held)[:16]}",
            binary_sha256=build,
        )
    if mode == EVALUATION:
        if freeze.get("mode") != "eval" or freeze.get("frozen") is not True:
            return _gate(
                name,
                FAIL,
                "held-out rows need an evaluation freeze of a clean tree "
                f"(mode {freeze.get('mode')}, frozen {freeze.get('frozen')})",
                binary_sha256=build,
            )
        if binding is None:
            return _gate(name, UNCHECKED, "the run directory has no freeze binding")
        if binding.get("fingerprint") != freeze.get("fingerprint"):
            return _gate(name, FAIL, "the run directory is bound to another freeze record")
    return _gate(
        name,
        PASS,
        f"one build, sha256 {build[:16]}, held by the freeze record of commit "
        f"{str(freeze.get('git_revision'))[:12]}",
        binary_sha256=build,
        git_revision=freeze.get("git_revision"),
    )


def gate_frozen_families(
    rows: Sequence[dict],
    order: Sequence[str],
    mode: str,
    run_manifest: Mapping | None,
    freeze: Mapping | None,
    root: Path = REPO,
) -> dict:
    """The rows come from the frozen family manifests of their split (the evaluation variants
    hold the test-only combined configuration): each row's ``family_digest`` is the digest the
    sweep recorded for the manifest file it read, that file is this split's manifest, and its
    bytes are the ones the freeze record hashed."""
    name = "frozen_families"
    if mode not in FAMILY_DIRS:
        return _gate(name, UNCHECKED, f"no frozen family manifests for {mode} parents")
    if run_manifest is None or not run_manifest.get("families"):
        return _gate(name, UNCHECKED, "no sweep run manifest given")
    fams = {f["name"]: f for f in run_manifest["families"]}
    if set(fams) != set(FAMILIES):
        return _gate(name, FAIL, f"the sweep read families {sorted(fams)}, not {list(FAMILIES)}")
    bad = sorted(
        {
            (r["scenario_family"], r.get("family_digest"))
            for r in rows
            if r["policy"] in order
            and r.get("family_digest") != fams[r["scenario_family"]].get("digest")
        }
    )
    if bad:
        return _gate(
            name,
            FAIL,
            f"{len(bad)} row family digests differ from the manifests the sweep read",
            examples=_first(bad),
        )
    rels = {f: f"{FAMILY_DIRS[mode]}/{FAMILY_FILE[f]}" for f in FAMILIES}
    # Every family's path is checked before the record is consulted, so a wrong manifest fails
    # the gate whether or not a freeze record was given.
    for f, rel in rels.items():
        path = fams[f].get("path")
        if not path or Path(path).resolve() != (root / rel).resolve():
            return _gate(name, FAIL, f"{f} was read from {path}, not the frozen {rel}")
    frozen = (freeze or {}).get("frozen_files")
    if frozen is None:
        return _gate(name, UNCHECKED, "no program freeze record given")
    for rel in rels.values():
        if frozen.get(rel) is None or frozen[rel] != _digest(root / rel):
            return _gate(name, FAIL, f"{rel} differs from the file the freeze record hashed")
    return _gate(name, PASS, f"the three {FAMILY_DIRS[mode]} manifests, as frozen")


def gate_underpowered_declared(rstar_doc: Mapping) -> dict:
    """Each decision is flagged underpowered, or not, from the development sizing frozen with
    the choice, before the evaluation parents are opened."""
    name = "underpowered_declared"
    ss = rstar_doc.get("sample_size")
    if not isinstance(ss, Mapping) or "underpowered" not in ss:
        return _gate(
            name, UNCHECKED, "the frozen rule file carries no development sizing (sample_size)"
        )
    ni = (ss.get("noninferiority_2pp_vs_best") or {}).get("underpowered")
    if ss["underpowered"] is None or ni is None:
        return _gate(name, UNCHECKED, "the development sizing could not size every decision")
    return _gate(
        name,
        PASS,
        underpowered_text(ss),
        improvement_underpowered=ss["underpowered"],
        noninferiority_underpowered=list(ni),
        required_parents=ss.get("required_parents"),
    )


def underpowered_text(ss: Mapping) -> str:
    """The underpowered declaration of the frozen development sizing, in words."""
    ni = (ss.get("noninferiority_2pp_vs_best") or {}).get("underpowered") or []
    imp = (
        f"the improvement decision is UNDERPOWERED (development sizing needs "
        f"{ss.get('required_parents')} parents, allocation 1,024)"
        if ss.get("underpowered")
        else f"the improvement decision is not underpowered ({ss.get('required_parents')} "
        "parents needed, allocation 1,024)"
    )
    nis = (
        "the 2-point noninferiority decision is UNDERPOWERED for "
        + ", ".join(short_name(p) for p in ni)
        if ni
        else "no 2-point noninferiority decision is underpowered"
    )
    return f"Declared before opening, from the frozen development sizing (simulated): {imp}; {nis}."


def verdict_gates(
    rows: Sequence[dict],
    m: Matrix,
    order: Sequence[str],
    seeds: Sequence[int],
    rstar_doc: Mapping,
    manifest: Mapping,
    reg: Mapping,
    mode: str,
    *,
    freeze: Mapping | None = None,
    binding: Mapping | None = None,
    run_manifest: Mapping | None = None,
) -> list[dict]:
    """Every gate of A's verdict boundary, evaluated on the rows and the frozen records
    (docs/amendments.md, "Conditions for not-available verdicts", row A; preregistration
    sections 1.2 G1, 1.3 and 2)."""
    complete = not m.missing and not m.duplicates
    return [
        _gate(
            "complete_matrix",
            PASS if complete else FAIL,
            f"{len(m.missing)} missing cells, {m.duplicates} duplicate rows",
        ),
        gate_development_matrix(rstar_doc, reg),
        gate_matched_draws(m, order, seeds),
        gate_distinct_parents(m, order, seeds),
        gate_impossible_floor(m, order, seeds),
        gate_frozen_choice(rows, order, rstar_doc, manifest),
        gate_one_build(rows, order, mode, freeze, binding),
        gate_frozen_families(rows, order, mode, run_manifest, freeze),
        gate_underpowered_declared(rstar_doc),
    ]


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
    freeze: Mapping | None = None,
    binding: Mapping | None = None,
) -> dict:
    """Everything the report needs, as plain data plus SVG strings.

    ``freeze`` is the program freeze record (``python/oal/program/freeze.py``) and ``binding``
    the run directory's freeze binding; with ``run_manifest`` (the sweep's) they are what the
    provenance gates read. A held-out run without them is not confirmatory."""
    an = manifest["analysis"]
    R = int(n_resamples or an["bootstrap_resamples"])
    seed = int(an["bootstrap_seed"])
    k = int(an["pairwise_comparisons"])
    conf = 1 - float(an["familywise_alpha"]) / k
    ra = rstar_doc["resource_aware"]
    order = protocol_order(manifest, ra)
    rstar = rstar_doc["rstar_as_run"]
    if rstar not in order:
        raise ValueError(f"frozen R* `{rstar}` is not one of the six contenders {order}")
    local, static = control_specs(manifest)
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
    m = build_matrix(with_funnel_shares(r for r in rows if r["policy"] in order), order, planned)
    seeds = list(m.complete_seeds)
    if len(seeds) < 2:
        raise ValueError("fewer than two complete parents; nothing to analyse")
    fcheck = funnel_check(m, order, seeds)
    complete = not m.missing
    a_rows = [r for r in rows if r["policy"] in order]
    gates = verdict_gates(
        a_rows,
        m,
        order,
        seeds,
        rstar_doc,
        manifest,
        reg,
        mode,
        freeze=freeze,
        binding=binding,
        run_manifest=run_manifest,
    )
    failed = [g for g in gates if g["status"] == FAIL and g["gate"] != "complete_matrix"]
    unchecked = [g for g in gates if g["status"] == UNCHECKED]
    if failed:
        status = "invalid: " + "; ".join(f"{g['gate']}: {g['detail']}" for g in failed)
    elif not complete:
        status = "pilot (incomplete parent matrix)"
    elif mode == EVALUATION and unchecked:
        status = "not confirmatory: gate(s) not evaluated: " + "; ".join(
            f"{g['gate']}: {g['detail']}" for g in unchecked
        )
    else:
        status = {DEVELOPMENT: "development", EVALUATION: "confirmatory", OTHER: "other seeds"}[
            mode
        ]
    confirmatory = mode == EVALUATION and status == "confirmatory"
    assert not confirmatory or all(g["status"] == PASS for g in gates)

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
        "fig_a2_finished.svg": figure_a2(order, m, seeds, "value_finished", mode, fcheck),
        "fig_a2_staged.svg": figure_a2(order, m, seeds, "value_staged", mode, fcheck),
        "fig_a2_staged_by_deadline.svg": figure_a2(
            order, m, seeds, "value_staged_by_deadline", mode, fcheck
        ),
        "fig_a2_accepted.svg": figure_a2(order, m, seeds, "value_accepted", mode, fcheck),
        "fig_a2_on_time.svg": figure_a2(order, m, seeds, "on_time_value", mode, fcheck),
        "fig_a3_vs_static.svg": figure_a3(order, adaptive, static, scores, mode),
        "fig_a3_vs_local.svg": figure_a3(order, adaptive, local, scores, mode),
        "fig_a3_uncut.svg": fig_uncut,
    }
    if confirmatory:
        verdict = (
            (
                "QUALIFYING: " + ", ".join(short_name(p) for p in rule["qualifying"])
                if rule["qualifying"]
                else "NO adaptive rule qualifies; the primary hypothesis is not supported"
            )
            + ". "
            + underpowered_text(rstar_doc["sample_size"])
        )
    elif failed:
        verdict = f"NO VERDICT: {status}."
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
        # Each gate of A's verdict boundary: pass, fail or not evaluated.
        "gates": gates,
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
        "uncut_ratio": uncut_ratios(order, m, seeds),
        "funnel_check": fcheck,
        "traces": traces,
        "cost": cost_from_manifest(run_manifest, len(rows)),
    }
    if mode == DEVELOPMENT:
        out["sample_size"] = sample_size_check(scores, adaptive, local, static)
    # The underpowered declaration frozen with the choice, before the held-out parents.
    out["sample_size_declared"] = rstar_doc.get("sample_size")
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
    gate_rows = "".join(
        f"<tr><td>{escape(g['gate'])}</td><td>{escape(g['status'])}</td>"
        f"<td>{escape(g['detail'])}</td></tr>"
        for g in s.get("gates", [])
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
        "<section><h2>Verdict gates</h2><table><thead><tr><th>gate</th><th>result</th>"
        f"<th>detail</th></tr></thead><tbody>{gate_rows}</tbody></table></section>"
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


# ----------------------------------------------------------------------------- exploratory

EXPLORE_LABEL = (
    "exploratory forecast sensitivity (protocol amendment 3, deviation entry 12; simulated): "
    "not a registered result and never part of a confirmatory decision"
)
OMIT_NOTE = (
    "routing limitation: with the return forecast omitted no node knows a ground route, so a "
    "live return contact goes unused; this is not robustness to a missing forecast"
)


def explore(rows: list[dict], parents: list[dict], order: Sequence[str]) -> tuple[list, dict]:
    """Labelled rows and a descriptive summary of the exploratory forecast families.

    Each row gains ``study_status = "exploratory"``, its variant and, for the shift variant,
    the parent's drawn shift. The summary gives, per variant and policy, the mean split and
    on-time shares over the nine ample conditions and the parents (equal weights), and for
    the shift variant the same per drawn shift. Descriptive only: no interval, no decision.
    """
    shift_of = {}
    for p in parents:
        name = p.get("scenario_family", "")
        if name.startswith("explore_shift_") and "draws" in p:
            shift_of[(name, p["regime"], int(p["seed"]))] = int(p["draws"]["forecast_shift_ppm"])
    out = []
    cells: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        name = r["scenario_family"]
        if not name.startswith("explore_") or r["policy"] not in order:
            raise ValueError(f"row {name}/{r['policy']} is not an exploratory forecast row")
        variant = name.split("_")[1]
        x = dict(r)
        x["study_status"] = "exploratory"
        x["analysis_label"] = EXPLORE_LABEL
        x["forecast_variant"] = variant
        key = (variant, r["policy"])
        if variant == "shift":
            ppm = shift_of[(name, r["regime"], int(r["seed"]))]
            x["forecast_shift_ppm"] = ppm
            cells[(variant, r["policy"], ppm)].append((r["split_share"], r["on_time_share"]))
        cells[key].append((r["split_share"], r["on_time_share"]))
        out.append(x)
    summary: dict = {"label": EXPLORE_LABEL, "variants": {}}
    for variant in sorted({k[0] for k in cells}):
        v: dict = {"policies": {}}
        if variant == "omit":
            v["note"] = OMIT_NOTE
        for p in order:
            xs = cells.get((variant, p), [])
            if not xs:
                continue
            entry = {
                "rows": len(xs),
                "mean_split_share": float(np.mean([a for a, _ in xs])),
                "mean_on_time_share": float(np.mean([b for _, b in xs])),
            }
            if variant == "shift":
                entry["by_shift_ppm"] = {
                    str(ppm): {
                        "rows": len(cells[(variant, p, ppm)]),
                        "mean_split_share": float(
                            np.mean([a for a, _ in cells[(variant, p, ppm)]])
                        ),
                    }
                    for ppm in sorted({k[2] for k in cells if len(k) == 3 and k[1] == p})
                }
            v["policies"][short_name(p)] = entry
        summary["variants"][variant] = v
    return out, summary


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
    a.add_argument(
        "--freeze", type=Path, help="the program freeze record (runs/program/freeze.json)"
    )
    a.add_argument("--policies", type=Path, default=POLICY_MANIFEST)
    a.add_argument("--resamples", type=int, help="override (tests only)")
    ex = sub.add_parser("explore", help="label and summarise the exploratory forecast rows")
    ex.add_argument("--rows", type=Path, required=True)
    ex.add_argument("--parents", type=Path, required=True)
    ex.add_argument("--rstar", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--policies", type=Path, default=POLICY_MANIFEST)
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
    if args.cmd == "explore":
        order = protocol_order(manifest, json.loads(args.rstar.read_text())["resource_aware"])
        try:
            labelled, summary = explore(rows, load_rows(args.parents), order)
        except (ValueError, KeyError) as e:
            print(f"a_rules explore: {e}", file=sys.stderr)
            return 2
        summary["rows_sha256"] = _digest(args.rows)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "rows_exploratory.jsonl").open("w") as fh:
            for r in labelled:
                fh.write(json.dumps(r) + "\n")
        (args.out / "explore_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"{EXPLORE_LABEL}\nwrote {args.out}")
        return 0
    if args.cmd == "tune":
        seeds = sorted({int(r["seed"]) for r in rows})
        if mode_of(seeds, reg) != DEVELOPMENT:
            print("a_rules tune: refusing; tuning reads split_dev parents only", file=sys.stderr)
            return 2
        try:
            doc = tune(rows, manifest, seeds)
        except ValueError as e:
            print(f"a_rules tune: {e}", file=sys.stderr)
            return 2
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
    freeze = json.loads(args.freeze.read_text()) if args.freeze else None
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
            freeze=freeze,
            binding=freezemod.binding(args.rows.parent),
        )
    except ValueError as e:
        print(f"a_rules analyse: {e}", file=sys.stderr)
        return 2
    s = result["summary"]
    s.update(analysis_binding(args.rows))  # rows digest, freeze fingerprint, code digest
    title = f"Experiment A: rule policies during a split ({s['mode']}, simulated)"
    write_outputs(result, args.out, title)
    print(f"status: {s['status']}; {s['verdict']}")
    for g in s["gates"]:
        print(f"  gate {g['gate']}: {g['status']} ({g['detail']})")
    print(table_markdown(result["table"], aggregate_only=True), end="")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import a_rules as _module  # noqa: PLW0406

    sys.exit(_module.main())
