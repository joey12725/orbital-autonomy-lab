"""Experiment E (protocol OAL-CPU-01, section 6): battery storage, thermal limits and useful
mission service on the 96-node parent under scripted periodic illumination.

Reads the directory written by ``oal-mission run`` (``rows.jsonl``, ``trajectories.jsonl``,
``timing.jsonl``, ``batches.jsonl``, ``run.json``) and writes ``analysis.json`` and
``report.html`` next to them::

    python -m oal.program.e_mission DIR [--resamples 50000] [--seed 20261214]

Confirmatory contrasts (split delivery share of the frozen cohort, in points):

1. E1 nominal, battery factor 1.25 minus 1.00 (the primary estimand);
2. E1 nominal, 1.00 minus 0.75;
3. the 1.25-minus-1.00 benefit under tight cooling minus the same benefit under nominal
   cooling (storage-by-cooling interaction).

Each uses a paired parent bootstrap (50,000 resamples, NumPy ``PCG64`` seeded 20261214) with
98.33% (Bonferroni over three) and 95% percentile intervals. A parent enters a contrast only
when every arm of that contrast converged at the incident; the full convergence matrix is
reported, and so is the same contrast over every parent as a descriptive sensitivity.

A confirmatory verdict is given only for the scored run: the held-out evaluation split, run
with ``--scored`` from a clean tree, every row marked ``scored``. On development seeds the
module computes the same numbers, labels them development, and refuses the verdict.

Every number is labelled: ``simulated`` (engine episodes under declared synthetic scenarios)
or ``measured`` (cost on the machine that ran them).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from oal.program import seeds
from oal.report.html import CSS
from oal.report.svg import Chart, bar_chart, nice_ticks
from oal.stats.paired import bootstrap_means, percentile_interval

RESAMPLES = 50_000
SEED = 20261214
ADJUSTED = 1 - 0.05 / 3  # 98.33%
NOMINAL = 0.95
RELEVANCE_POINTS = 5.0
# Held-out parents: namespace mission_eval of the seed registry (experiments/program/seeds.toml).
EVAL_PARENTS = len(seeds.expand(seeds.load(), "mission_eval"))
FACTORS = (0.75, 1.0, 1.25)
E1_ARMS = tuple(f"E1-{c}-{f:.2f}" for c in ("nominal", "tight") for f in FACTORS)
COLD_ARMS = tuple(f"{s}-nominal-{f:.2f}" for s in ("E2", "E3") for f in FACTORS)
ALL_ARMS = E1_ARMS + COLD_ARMS


@dataclass(frozen=True)
class Contrast:
    """A linear combination of arm shares: ``sum(weight * share)``, reported in points."""

    name: str
    label: str
    terms: tuple[tuple[str, float], ...]
    # Which side of zero the adjusted interval must clear for the preregistered claim.
    direction: str  # "positive" or "negative"

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(a for a, _ in self.terms)


CONFIRMATORY = (
    Contrast(
        "storage_125_vs_100",
        "Nominal periodic 1.25 minus 1.00 (primary)",
        (("E1-nominal-1.25", 1.0), ("E1-nominal-1.00", -1.0)),
        "positive",
    ),
    Contrast(
        "storage_100_vs_075",
        "Nominal periodic 1.00 minus 0.75",
        (("E1-nominal-1.00", 1.0), ("E1-nominal-0.75", -1.0)),
        "positive",
    ),
    Contrast(
        "interaction",
        "Tight (1.25 - 1.00) minus nominal (1.25 - 1.00)",
        (
            ("E1-tight-1.25", 1.0),
            ("E1-tight-1.00", -1.0),
            ("E1-nominal-1.25", -1.0),
            ("E1-nominal-1.00", 1.0),
        ),
        "negative",
    ),
)

SENSITIVITY = tuple(
    Contrast(
        f"{s.lower()}_{hi}_vs_{lo}",
        f"{s} cold start {hi_f:.2f} minus {lo_f:.2f}",
        ((f"{s}-nominal-{hi_f:.2f}", 1.0), (f"{s}-nominal-{lo_f:.2f}", -1.0)),
        "positive",
    )
    for s in ("E2", "E3")
    for hi, lo, hi_f, lo_f in (("125", "100", 1.25, 1.0), ("100", "075", 1.0, 0.75))
)


@dataclass
class Estimate:
    name: str
    label: str
    parents: int
    excluded: list[int]
    estimate: float
    adjusted: tuple[float, float]
    nominal: tuple[float, float]
    clears: bool
    relevant: bool
    evidence: str = "simulated"


@dataclass
class Verdict:
    confirmatory: bool
    reason: str
    claims: dict[str, str] = field(default_factory=dict)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def share_table(rows: Iterable[Mapping]) -> dict[int, dict[str, float]]:
    """``{seed: {arm: split_share}}``. Duplicated (seed, arm) rows are an error."""
    out: dict[int, dict[str, float]] = {}
    for r in rows:
        seed, arm = int(r["seed"]), str(r["arm"])
        if arm in out.setdefault(seed, {}):
            raise ValueError(f"duplicate row for parent {seed}, arm {arm}")
        out[seed][arm] = float(r["split_share"])
    return out


def convergence_matrix(rows: Iterable[Mapping]) -> dict[int, dict[str, dict]]:
    """``{seed: {E1 arm: {...}}}`` with the first converged cycle, the verdict at the incident,
    the warm-up length and the failing criteria."""
    out: dict[int, dict[str, dict]] = {}
    for r in rows:
        if not str(r["arm"]).startswith("E1"):
            continue
        c = r.get("convergence", {})
        out.setdefault(int(r["seed"]), {})[str(r["arm"])] = {
            "first_converged": c.get("first_converged"),
            "at_incident": bool(c.get("at_incident")),
            "warm_cycles": r.get("layout", {}).get("warm_cycles"),
            "reason": c.get("reason"),
        }
    return out


def converged(matrix: Mapping[int, Mapping[str, Mapping]], seed: int, arms: Sequence[str]) -> bool:
    m = matrix.get(seed, {})
    return all(m.get(a, {}).get("at_incident", False) for a in arms if a.startswith("E1"))


def contrast_values(
    shares: Mapping[int, Mapping[str, float]], c: Contrast, seeds: Sequence[int]
) -> np.ndarray:
    return np.array([100.0 * sum(w * shares[s][a] for a, w in c.terms) for s in seeds], dtype=float)


def estimate(
    shares: Mapping[int, Mapping[str, float]],
    matrix: Mapping[int, Mapping[str, Mapping]],
    c: Contrast,
    *,
    require_convergence: bool,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Estimate | None:
    """One contrast over the parents that have every arm (and, if required, converged)."""
    have = sorted(s for s, arms in shares.items() if all(a in arms for a in c.arms))
    keep = [s for s in have if not require_convergence or converged(matrix, s, c.arms)]
    excluded = sorted(set(have) - set(keep))
    if not keep:
        return None
    d = contrast_values(shares, c, keep)
    boot = bootstrap_means(d, resamples, seed)
    adj = percentile_interval(boot, ADJUSTED)
    nom = percentile_interval(boot, NOMINAL)
    lo, hi = float(adj[0]), float(adj[1])
    est = float(d.mean())
    clears = lo > 0 if c.direction == "positive" else hi < 0
    relevant = est >= RELEVANCE_POINTS if c.direction == "positive" else est <= -RELEVANCE_POINTS
    return Estimate(
        name=c.name,
        label=c.label,
        parents=len(keep),
        excluded=excluded,
        estimate=est,
        adjusted=(lo, hi),
        nominal=(float(nom[0]), float(nom[1])),
        clears=bool(clears),
        relevant=bool(relevant),
    )


def verdict(run: Mapping, rows: Sequence[Mapping], estimates: Mapping[str, Estimate | None]):
    """Confirmatory only for the complete scored run; otherwise refuse and say why."""
    reasons = []
    if run.get("split") != "eval":
        reasons.append(f"split is {run.get('split')!r}, not the held-out evaluation seeds")
    if not run.get("scored"):
        reasons.append("the run was not made with --scored")
    if run.get("tree_dirty", True):
        reasons.append("the run's tree was not clean")
    if any(r.get("study_status") != "scored" for r in rows):
        reasons.append("some rows are not marked scored")
    parents = {int(r["seed"]) for r in rows}
    if len(parents) < EVAL_PARENTS:
        reasons.append(f"{len(parents)} of {EVAL_PARENTS} parents present")
    if reasons:
        return Verdict(False, "confirmatory verdict refused: " + "; ".join(reasons))
    claims = {}
    for c in CONFIRMATORY:
        e = estimates.get(c.name)
        if e is None:
            claims[c.name] = "unavailable: no parent has every arm converged"
            continue
        if c.direction == "positive":
            claims[c.name] = (
                "positive storage effect (adjusted lower bound above zero)"
                if e.clears
                else "no positive storage effect shown"
            )
        else:
            claims[c.name] = (
                "attenuation under tight cooling supported (adjusted upper bound below zero)"
                if e.clears
                else "attenuation not shown"
            )
        claims[c.name] += (
            f"; estimate {'reaches' if e.relevant else 'does not reach'} the "
            f"{RELEVANCE_POINTS:g}-point relevance benchmark"
        )
    return Verdict(True, "scored run complete", claims)


def mean_by_arm(rows: Iterable[Mapping], path: Sequence[str]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for r in rows:
        v: object = r
        for p in path:
            v = v.get(p) if isinstance(v, Mapping) else None
        if isinstance(v, int | float) and not isinstance(v, bool):
            acc.setdefault(str(r["arm"]), []).append(float(v))
    return {a: float(np.mean(v)) for a, v in acc.items()}


DIAGNOSTICS = {
    "split_share": ("split_share",),
    "cohort_jobs": ("score", "cohort_jobs"),
    "value_finished": ("score", "value_finished"),
    "value_staged": ("score", "value_staged"),
    "value_on_time": ("score", "value_on_time"),
    "outstanding_value": ("score", "outstanding_value"),
    "on_time_share_all": ("mission", "on_time_share_all"),
    "outside_moved": ("mission", "outside_moved"),
    "outside_unfinished": ("mission", "outside_unfinished"),
    "reserve_time_island_cut_s": ("mission", "reserve_time", "island_cut_s"),
    "reserve_time_fleet_incident_s": ("mission", "reserve_time", "fleet_incident_s"),
    "throttle_time_island_cut_s": ("mission", "throttle_time", "island_cut_s"),
    "throttle_time_fleet_incident_s": ("mission", "throttle_time", "fleet_incident_s"),
    "harvested_j_fleet_incident": ("mission", "fleet_energy_incident", "harvested_j"),
    "curtailed_j_fleet_incident": ("mission", "fleet_energy_incident", "curtailed_j"),
    "deficit_j_fleet_incident": ("mission", "fleet_energy_incident", "deficit_j"),
    "energy_residual_max": ("mission", "energy_residual_max"),
    "min_reserve_margin_ppm_island": ("mission", "min_reserve_margin_ppm_island"),
    "peak_temp_mk_island": ("mission", "peak_temp_mk_island"),
    "peak_temp_mk_fleet": ("mission", "peak_temp_mk_fleet"),
    "attempts_aborted": ("mission", "attempts_aborted"),
    "bus_safe_entries": ("mission", "bus_safe_entries"),
    "thermal_trips": ("mission", "thermal_trips"),
    "return_window_utilisation": ("mission", "return_window_utilisation"),
    "relay_result_bytes_incident": ("mission", "relay_result_bytes_incident"),
}


def diagnostics(rows: Sequence[Mapping]) -> dict[str, dict[str, float]]:
    """Per-arm means of the section 6 diagnostics (simulated)."""
    return {k: mean_by_arm(rows, p) for k, p in DIAGNOSTICS.items()}


def asset_examples(rows: Sequence[Mapping]) -> dict[str, dict | None]:
    """One parent where 1.25 changes the nominal E1 outcome against 1.00, and one where not."""
    by = {(int(r["seed"]), str(r["arm"])): r for r in rows}
    seeds = sorted({s for s, _ in by})
    diffs = []
    for s in seeds:
        hi, lo = by.get((s, "E1-nominal-1.25")), by.get((s, "E1-nominal-1.00"))
        if hi and lo:
            diffs.append((float(hi["split_share"]) - float(lo["split_share"]), s, hi, lo))

    def describe(item):
        if item is None:
            return None
        d, s, hi, lo = item
        return {
            "seed": s,
            "share_1.00": lo["split_share"],
            "share_1.25": hi["split_share"],
            "difference_points": 100 * d,
            "island": lo.get("layout", {}).get("island"),
            "island_initial_usable_kwh_1.00": lo.get("island_initial_usable_kwh"),
            "island_soc_ppm_at_cut_1.00": [n.get("soc_ppm") for n in lo.get("island_at_cut", [])],
            "island_soc_ppm_at_cut_1.25": [n.get("soc_ppm") for n in hi.get("island_at_cut", [])],
            "island_reserve_time_cut_s": {
                "1.00": lo.get("mission", {}).get("reserve_time", {}).get("island_cut_s"),
                "1.25": hi.get("mission", {}).get("reserve_time", {}).get("island_cut_s"),
            },
        }

    changed = max((x for x in diffs if x[0] != 0), key=lambda x: abs(x[0]), default=None)
    same = next((x for x in diffs if x[0] == 0), None)
    return {"changes": describe(changed), "does_not_change": describe(same)}


def cost(timing: Sequence[Mapping], batches: Sequence[Mapping]) -> dict:
    """Measured cost per arm and the projection of the full evaluation run."""
    out: dict = {"evidence": "measured"}
    for kind, pred in (
        ("E1", lambda a: a.startswith("E1")),
        ("E2/E3", lambda a: not a.startswith("E1")),
    ):
        t = [x for x in timing if pred(str(x["arm"])) and x.get("thread_cpu_s") is not None]
        if t:
            out[kind] = {
                "arms": len(t),
                "cpu_s_mean": float(np.mean([x["thread_cpu_s"] for x in t])),
                "cpu_s_max": float(np.max([x["thread_cpu_s"] for x in t])),
                "events_per_s_mean": float(np.mean([x["events_per_s"] for x in t])),
            }
    rss = [b["peak_rss_mib"] for b in batches if b.get("peak_rss_mib")]
    out["peak_rss_mib"] = max(rss) if rss else None
    if "E1" in out and "E2/E3" in out:
        per_parent = 6 * out["E1"]["cpu_s_mean"] + 6 * out["E2/E3"]["cpu_s_mean"]
        total = EVAL_PARENTS * per_parent
        out["projection"] = {
            "evidence": "measured cost, projected",
            "cpu_s_per_parent": per_parent,
            "cpu_s_768_arms": total,
            "core_minutes": total / 60,
            "wall_minutes_ideal": {w: total / w / 60 for w in (8, 20)},
        }
    return out


# ----- figures ---------------------------------------------------------------------------


def _polyline(chart: Chart, pts: Sequence[tuple[float, float]], series: int, cls: str = "") -> None:
    p = " ".join(f"{chart.sx(x):.1f},{chart.sy(y):.1f}" for x, y in pts)
    colour = f"var(--s{series % 8 + 1})" if series < 8 else "var(--neutral)"
    chart.layers.append(
        f'<polyline class="{cls}" points="{p}" fill="none" stroke="{colour}" '
        f'stroke-width="{1 if cls == "faint" else 2}" '
        f'stroke-opacity="{0.35 if cls == "faint" else 1}"/>'
    )


def storage_plot(shares: Mapping[int, Mapping[str, float]], cooling: str) -> str:
    ticks_y = [0.0, 0.25, 0.5, 0.75, 1.0]
    ch = Chart(
        x_domain=(0.7, 1.3),
        y_domain=(0.0, 1.0),
        x_label="battery factor",
        y_label="split delivery share",
    )
    ch.axes(list(FACTORS), ticks_y, x_fmt=lambda v: f"{v:.2f}")
    arms = [f"E1-{cooling}-{f:.2f}" for f in FACTORS]
    for s in sorted(shares):
        if all(a in shares[s] for a in arms):
            _polyline(
                ch, [(f, shares[s][a]) for f, a in zip(FACTORS, arms, strict=True)], 8, "faint"
            )
    for f, a in zip(FACTORS, arms, strict=True):
        v = [shares[s][a] for s in shares if a in shares[s]]
        if v:
            m = float(np.mean(v))
            ch.marker(
                f, m, 0 if cooling == "nominal" else 1, title=f"{a}: mean {m:.3f} (n={len(v)})"
            )
    return ch.render(
        f"Paired storage-factor plot, E1 {cooling} cooling",
        "Each faint line is one parent across the three battery factors; markers are means.",
    )


def trajectory_plot(traj: Sequence[Mapping], seed: int, cooling: str, what: str) -> str:
    arms = [f"E1-{cooling}-{f:.2f}" for f in FACTORS]
    series = [t for t in traj if int(t["seed"]) == seed and t["arm"] in arms]
    if not series:
        return ""
    t_max = max(x["t_s"] for t in series for x in t["ticks"]) / 3600
    if what == "soc":
        lo, hi, label = 0.0, 100.0, "island minimum charge (% of capacity)"
    else:
        temps = [
            max(tt for _, tt in x["island"]) / 1000
            for t in series
            for x in t["ticks"]
            if x["island"]
        ]
        lo, hi = math.floor(min(temps) / 10) * 10, math.ceil(max(temps) / 10) * 10
        label = "island maximum temperature (K)"
    ch = Chart(
        x_domain=(0.0, t_max),
        y_domain=(lo, hi),
        x_label="time (h)",
        y_label=label,
        width=640,
    )
    ch.axes(nice_ticks(0.0, t_max, 6), nice_ticks(lo, hi, 5))
    for i, t in enumerate(sorted(series, key=lambda t: t["arm"])):
        pts = []
        for x in t["ticks"]:
            if not x["island"]:
                continue
            y = (
                min(s for s, _ in x["island"]) / 1e4
                if what == "soc"
                else max(tt for _, tt in x["island"]) / 1000
            )
            pts.append((x["t_s"] / 3600, y))
        _polyline(ch, pts, i)
        if pts:
            ch.text(
                ch.sx(pts[-1][0]) - 4,
                ch.sy(pts[-1][1]) - 6,
                t["arm"][-4:],
                anchor="end",
                cls="direct",
            )
    return ch.render(
        f"Battery and temperature trajectory, parent {seed}, E1 {cooling}",
        "Warm-up and scored incident; one line per battery factor.",
    )


def bottleneck_plot(diag: Mapping[str, Mapping[str, float]]) -> str:
    labels, values, series = [], [], []
    for i, a in enumerate(E1_ARMS):
        cj = diag["cohort_jobs"].get(a)
        if not cj:
            continue
        for j, k in enumerate(("value_finished", "value_staged", "value_on_time")):
            v = diag[k].get(a)
            if v is not None:
                labels.append(f"{a} {k.removeprefix('value_')}")
                values.append(v / cj)
                series.append(j)
    if not labels:
        return ""
    return bar_chart(
        labels,
        values,
        series,
        x_label="share of the frozen cohort (mean over parents)",
        title="Bottleneck decomposition",
        description="Finished, staged for ground and delivered on time, per E1 arm.",
        value_fmt=lambda v: f"{v:.2f}",
    )


# ----- report ----------------------------------------------------------------------------


def _fmt_ci(e: Estimate | None, which: str) -> str:
    if e is None:
        return "unavailable"
    lo, hi = getattr(e, which)
    return f"[{lo:+.2f}, {hi:+.2f}]"


def _estimate_rows(ests: Sequence[Estimate | None], names: Sequence[str]) -> str:
    out = []
    for n, e in zip(names, ests, strict=True):
        if e is None:
            out.append(f"<tr><td>{escape(n)}</td><td colspan=5>unavailable</td></tr>")
            continue
        out.append(
            f"<tr><td>{escape(e.label)}</td><td class=num>{e.parents}</td>"
            f"<td class=num>{e.estimate:+.2f}</td><td class=num>{_fmt_ci(e, 'adjusted')}</td>"
            f"<td class=num>{_fmt_ci(e, 'nominal')}</td><td>{len(e.excluded)}</td></tr>"
        )
    return "".join(out)


def render(analysis: Mapping, figures: Mapping[str, str]) -> str:
    status = analysis["status"]
    v = analysis["verdict"]
    head = (
        "<tr><th>Contrast</th><th class=num>Parents</th><th class=num>Estimate (points)</th>"
        "<th class=num>98.33% interval</th><th class=num>95% interval</th>"
        "<th>Excluded (not converged)</th></tr>"
    )

    def table(key: str, cs: Sequence[Contrast]) -> str:
        ests = [
            None if analysis[key].get(c.name) is None else Estimate(**analysis[key][c.name])
            for c in cs
        ]
        return (
            f"<div class=table-wrap><table>{head}"
            f"{_estimate_rows(ests, [c.label for c in cs])}</table></div>"
        )

    cm = analysis["convergence_matrix"]
    cm_rows = "".join(
        f"<tr><td>{s}</td>"
        + "".join(
            "<td>"
            + escape(
                "missing"
                if a not in cm[s]
                else (
                    f"yes (first {cm[s][a]['first_converged']})"
                    if cm[s][a]["at_incident"]
                    else f"no: {cm[s][a]['reason'] or ''}"
                )
            )
            + "</td>"
            for a in E1_ARMS
        )
        + "</tr>"
        for s in sorted(cm, key=int)
    )
    c = analysis["cost"]
    cost_txt = escape(json.dumps(c, indent=1, sort_keys=True))
    claims = "".join(f"<li>{escape(k)}: {escape(x)}</li>" for k, x in v["claims"].items())
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Experiment E: storage and thermal limits</title><style>{CSS}</style></head>"
        "<body><main>"
        "<header><h1>Experiment E: battery storage, thermal limits and mission service</h1>"
        f"<p><span class='ev ev-simulated'>simulated</span> {escape(status)}. "
        "Scripted periodic illumination; synthetic engineering assumptions.</p>"
        f"<p><strong>{escape(v['reason'])}</strong></p>"
        + (f"<ul>{claims}</ul>" if claims else "")
        + "</header>"
        "<section><h2>Confirmatory contrasts (converged parents)</h2>"
        + table("confirmatory", CONFIRMATORY)
        + "<h3>Same contrasts over every parent (descriptive)</h3>"
        + table("all_parents", CONFIRMATORY)
        + "<h3>Cold-start sensitivities (not averaged into the periodic outcome)</h3>"
        + table("sensitivity", SENSITIVITY)
        + "</section><section><h2>Figures</h2>"
        + "".join(f"<figure>{svg}</figure>" for svg in figures.values() if svg)
        + "</section><section><h2>Convergence matrix</h2><div class=table-wrap><table><tr>"
        "<th>Parent</th>"
        + "".join(f"<th>{escape(a)}</th>" for a in E1_ARMS)
        + f"</tr>{cm_rows}</table></div></section>"
        "<section><h2>Asset-level examples</h2><pre>"
        + escape(json.dumps(analysis["examples"], indent=1))
        + "</pre></section>"
        "<section><h2>Cost <span class='ev ev-measured'>measured</span></h2><pre>"
        + cost_txt
        + "</pre></section></main></body></html>"
    )


def analyse(directory: Path, *, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    rows = read_jsonl(directory / "rows.jsonl")
    if not rows:
        raise SystemExit(f"{directory}: no rows.jsonl")
    run = (
        json.loads((directory / "run.json").read_text())
        if (directory / "run.json").exists()
        else {}
    )
    shares = share_table(rows)
    matrix = convergence_matrix(rows)

    def block(cs: Sequence[Contrast], require: bool) -> dict:
        out = {}
        for c in cs:
            e = estimate(
                shares, matrix, c, require_convergence=require, resamples=resamples, seed=seed
            )
            out[c.name] = None if e is None else asdict(e)
        return out

    confirmatory = block(CONFIRMATORY, True)
    v = verdict(
        run,
        rows,
        {k: None if x is None else Estimate(**x) for k, x in confirmatory.items()},
    )
    split = run.get("split", "unknown")
    status = (
        "scored evaluation run"
        if v.confirmatory
        else f"{'development' if split == 'dev' else split} run, not confirmatory"
    )
    diag = diagnostics(rows)
    analysis = {
        "experiment": "E",
        "protocol": "OAL-CPU-01 section 6",
        "evidence": "simulated",
        "status": status,
        "split": split,
        "bootstrap": {"resamples": resamples, "generator": "PCG64", "seed": seed},
        "verdict": asdict(v),
        "confirmatory": confirmatory,
        "all_parents": block(CONFIRMATORY, False),
        "sensitivity": block(SENSITIVITY, False),
        "convergence_matrix": {str(k): x for k, x in sorted(matrix.items())},
        "diagnostics": diag,
        "examples": asset_examples(rows),
        "cost": cost(
            read_jsonl(directory / "timing.jsonl"), read_jsonl(directory / "batches.jsonl")
        ),
        "run": {
            k: run.get(k)
            for k in (
                "revision",
                "config_digest",
                "placement",
                "placement_source",
                "warm_ladder",
                "workers",
                "split",
                "scored",
            )
        },
    }
    traj = read_jsonl(directory / "trajectories.jsonl")
    first = min(shares) if shares else None
    figures = {
        "storage_nominal": storage_plot(shares, "nominal"),
        "storage_tight": storage_plot(shares, "tight"),
        "soc": trajectory_plot(traj, first, "nominal", "soc") if first is not None else "",
        "temp": trajectory_plot(traj, first, "tight", "temp") if first is not None else "",
        "bottleneck": bottleneck_plot(diag),
    }
    (directory / "analysis.json").write_text(json.dumps(analysis, indent=1, sort_keys=True))
    (directory / "report.html").write_text(render(analysis, figures))
    return analysis


def summary(a: Mapping) -> str:
    lines = [f"Experiment E ({a['status']}; evidence: simulated)", a["verdict"]["reason"]]
    for key, title in (("confirmatory", "converged parents"), ("all_parents", "every parent")):
        lines.append(f"-- {title}")
        for c in CONFIRMATORY:
            e = a[key].get(c.name)
            if e is None:
                lines.append(f"{c.label}: unavailable")
                continue
            lo, hi = e["adjusted"]
            nlo, nhi = e["nominal"]
            lines.append(
                f"{c.label}: {e['estimate']:+.2f} pts, 98.33% [{lo:+.2f}, {hi:+.2f}], "
                f"95% [{nlo:+.2f}, {nhi:+.2f}], n={e['parents']}, excluded={len(e['excluded'])}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("directory", type=Path)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    a = analyse(args.directory, resamples=args.resamples, seed=args.seed)
    print(summary(a))
    print(f"wrote {args.directory / 'analysis.json'} and {args.directory / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
