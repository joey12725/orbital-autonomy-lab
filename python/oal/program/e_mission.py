"""Experiment E (protocol OAL-CPU-01, section 6): battery storage, thermal limits and useful
mission service on the 96-node parent under scripted periodic illumination.

Reads the directory written by ``oal-mission run`` (``rows.jsonl``, ``trajectories.jsonl``,
``timing.jsonl``, ``batches.jsonl``, ``run.json``) and writes ``analysis.json`` and
``report.html`` next to them::

    python -m oal.program.e_mission DIR [--dev DEV_DIR] [--resamples 50000] [--seed 20261214]
    python -m oal.program.e_mission DEV_DIR --lock-mask
    python -m oal.program.e_mission DEV_DIR --check-mask [--binary OAL_MISSION] [--revision REV]

Confirmatory contrasts (split delivery share of the frozen cohort, in points):

1. E1 nominal, battery factor 1.25 minus 1.00 (the primary estimand);
2. E1 nominal, 1.00 minus 0.75;
3. the 1.25-minus-1.00 benefit under tight cooling minus the same benefit under nominal
   cooling (storage-by-cooling interaction).

The periodic-state rule as amended (amendment 7, deviation entries 42 and 43):

- A contrast is **eligible** for a periodic verdict only if every one of its arms converged
  at the incident on all eight development parents (``--dev``, the development run of the
  same build; a development analysis reads itself).
- An eligible contrast has a **verdict** only if every one of its arms converged on all 64
  evaluation parents. Parents are never filtered on convergence: one failed pair makes that
  periodic contrast unavailable. A verdict uses the paired parent bootstrap (50,000
  resamples, NumPy ``PCG64`` seeded 20261214) with the three-contrast correction, 98.33%,
  kept even when a reduced tier runs only the primary contrast, and 95% beside it.
- Separately and always, the same paired differences after exactly 24 warm-up cycles over
  every assigned parent, regardless of convergence, with 95% descriptive intervals. They are
  exploratory and possibly non-stationary.

The eligibility mask (ruling F before the freeze): the development analysis of the complete
8 x 12 development run is locked per periodic contrast in ``eligibility.json`` beside its rows
and trajectories (``--lock-mask``) before any evaluation parent is run, and an evaluation
analysis reads only that lock, never the development rows afresh. The lock records the build,
the hashes of the rows, trajectories and run record it was computed from and the convergence
matrix; a relock never turns a failed contrast eligible again. The confidence level is the
three-contrast 98.33% whatever the mask. A thermal explanation of an attenuation also needs
observed thermal throttling or thermal trips in the tight arms; and without a passed G5 (the
physics, isolation and custody gate) the 24-cycle and cold-start blocks are not service
evidence.

A confirmatory verdict is given only for the scored run: the held-out evaluation split, run
with ``--scored`` from a clean tree, every row marked ``scored`` and carrying the run's
fingerprint. Arms outside the run's tier are **not run**; assigned rows that are missing make
a contrast **incomplete**. On development seeds the module computes the same numbers, labels
them development, and refuses the verdict.

Every number is labelled: ``simulated`` (engine episodes under declared synthetic scenarios)
or ``measured`` (cost on the machine that ran them).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from oal.program import seeds, write_atomic
from oal.program.freeze import _sha as _sha256
from oal.program.freeze import analysis_binding
from oal.report.html import CSS
from oal.report.svg import Chart, bar_chart, nice_ticks
from oal.stats.paired import bootstrap_means, percentile_interval

RESAMPLES = 50_000
SEED = 20261214
# The three-contrast correction, kept even when only the primary contrast is run.
ADJUSTED = 1 - 0.05 / 3  # 98.33%
NOMINAL = 0.95
RELEVANCE_POINTS = 5.0
WARM_CYCLES = 24
CRITERIA = ("charge", "temperature", "pending_work", "backlog_growth", "bus_violation")
# Parents: namespaces mission_dev and mission_eval of the seed registry
# (experiments/program/seeds.toml).
DEV_SEEDS = tuple(int(s) for s in seeds.expand(seeds.load(), "mission_dev"))
EVAL_SEEDS = tuple(int(s) for s in seeds.expand(seeds.load(), "mission_eval"))
DEV_PARENTS = len(DEV_SEEDS)
EVAL_PARENTS = len(EVAL_SEEDS)
FACTORS = (0.75, 1.0, 1.25)
E1_ARMS = tuple(f"E1-{c}-{f:.2f}" for c in ("nominal", "tight") for f in FACTORS)
COLD_ARMS = tuple(f"{s}-nominal-{f:.2f}" for s in ("E2", "E3") for f in FACTORS)
ALL_ARMS = E1_ARMS + COLD_ARMS
MASK_SCHEMA = "oal.program.e.eligibility/1"
MASK_FILE = "eligibility.json"
JUDGED_CYCLES = [22, 23, 24]
TRANSIENT_WARNING = (
    "transient-state warning: the arms need not have reached a periodic state by cycle 24, so "
    "these differences describe a finite-duration run and may change with a longer warm-up"
)
# The adviser's lead for E when the locked mask is all false (ruling F): its first sentence is
# also E's verdict in the main report's opening, so the two surfaces say the same thing.
PERIODIC_SHORT = "Periodic operation was not demonstrated in development."
PERIODIC_NOT_DEMONSTRATED = (
    PERIODIC_SHORT + " All three periodic comparisons were ineligible before evaluation."
)
ONE_HISTORY = (
    "The convergence rule tests near-repetition at one phase across all nodes, so irregular "
    "redistribution can fail it even with little aggregate drift. Failing it shows neither "
    "instability nor stationarity, nor permanent non-convergence: a longer warm-up need not "
    "fail. The 24 cycles are one carried history per arm: they supply no independent "
    "replication and no average over incident phases."
)
# The exploratory differences after exactly 24 scripted cycles are never named by the periodic
# contrasts ("periodic", "primary"): one plain name per contrast, the same in E's own report and
# in the program report.
AFTER_24_LABEL = {
    "storage_125_vs_100": "battery 125% minus 100%, nominal cooling",
    "storage_100_vs_075": "battery 100% minus 75%, nominal cooling",
    "interaction": "tight minus nominal cooling, of (battery 125% minus 100%)",
}
AFTER_24_PREFIX = "E1 after 24 scripted cycles: "


def after_24_label(c: Contrast) -> str:
    """The exploratory row's name of a confirmatory contrast, or a cold-start sensitivity's
    plain name ('E2 cold start: battery 125% minus 100%')."""
    plain = AFTER_24_LABEL.get(c.name)
    if plain is not None:
        return AFTER_24_PREFIX + plain
    m = re.match(r"(E\d) cold start ([\d.]+) minus ([\d.]+)$", c.label)
    if not m:
        return c.label
    hi, lo = (round(float(x) * 100) for x in m.group(2, 3))
    return f"{m.group(1)} cold start: battery {hi}% minus {lo}%"


EXPLORATORY_LABEL = (
    "exploratory: after exactly 24 warm-up cycles over every assigned parent, regardless of "
    "convergence; possibly non-stationary"
)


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
    estimate: float
    nominal: tuple[float, float]
    adjusted: tuple[float, float] | None = None
    clears: bool | None = None
    relevant: bool | None = None
    evidence: str = "simulated"
    note: str = ""


@dataclass
class Periodic:
    """The periodic-state outcome of one confirmatory contrast."""

    name: str
    label: str
    # "verdict", "development", "unavailable", "not run" or "incomplete".
    status: str
    reason: str
    eligible: bool
    eligibility: str
    estimate: Estimate | None = None


@dataclass
class Verdict:
    confirmatory: bool
    reason: str
    claims: dict[str, str] = field(default_factory=dict)


# ----- reading -------------------------------------------------------------------------------


class MissionInputError(ValueError):
    """The analysis refuses its input: no rows, or a line that does not parse (exit 2)."""


def read_jsonl(path: Path) -> list[dict]:
    """Every line of a JSON-lines file; a line that does not parse is an error, not skipped."""
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise MissionInputError(f"{path} line {i} does not parse: {e}") from e
    return out


def last_by_key(items: Iterable[Mapping]) -> list[Mapping]:
    """One item per ``(seed, arm)``, the last written (a trajectory can be rewritten when its
    arm reran after an interruption before its row was written)."""
    by: dict[tuple[int, str], Mapping] = {}
    for x in items:
        by[(int(x["seed"]), str(x["arm"]))] = x
    return [by[k] for k in sorted(by)]


def share_table(rows: Iterable[Mapping]) -> dict[int, dict[str, float]]:
    """``{seed: {arm: split_share}}``. Duplicated (seed, arm) rows are an error."""
    out: dict[int, dict[str, float]] = {}
    for r in rows:
        seed, arm = int(r["seed"]), str(r["arm"])
        if arm in out.setdefault(seed, {}):
            raise ValueError(f"duplicate row for parent {seed}, arm {arm}")
        out[seed][arm] = float(r["split_share"])
    return out


def provenance_problems(run: Mapping, rows: Sequence[Mapping]) -> list[str]:
    """Why these rows cannot be read as one run: a missing fingerprint, rows whose fingerprint
    differs from the run's, or rows outside the run's selection."""
    fp = run.get("fingerprint")
    if not fp:
        return ["run.json records no fingerprint"]
    out = []
    mixed = sorted({(int(r["seed"]), str(r["arm"])) for r in rows if r.get("fingerprint") != fp})
    if mixed:
        out.append(f"{len(mixed)} rows carry another fingerprint (mixed provenance)")
    seeds_ = {int(s) for s in run.get("seeds", [])}
    arms_ = set(run.get("arms", []))
    outside = [r for r in rows if int(r["seed"]) not in seeds_ or str(r["arm"]) not in arms_]
    if outside:
        out.append(f"{len(outside)} rows lie outside the run's selection")
    return out


def mask_all_false(analysis: Mapping) -> bool:
    """True when the locked eligibility mask (or, without one, the development eligibility the
    analysis read) makes all three periodic comparisons ineligible."""
    mask = (analysis.get("eligibility_mask") or {}).get("mask")
    if isinstance(mask, Mapping) and mask:
        return not any(bool(v) for v in mask.values())
    periodic = analysis.get("periodic") or {}
    return bool(periodic) and not any(p.get("eligible") for p in periodic.values())


def convergence_matrix(rows: Iterable[Mapping]) -> dict[int, dict[str, dict]]:
    """``{seed: {E1 arm: {...}}}``: the verdict at the incident, first eligibility, the judged
    cycles with their per-criterion values, the failing criteria and the reason."""
    out: dict[int, dict[str, dict]] = {}
    for r in rows:
        if not str(r["arm"]).startswith("E1"):
            continue
        c = r.get("convergence", {})
        judged = set(c.get("judged_cycles") or [])
        out.setdefault(int(r["seed"]), {})[str(r["arm"])] = {
            "at_incident": bool(c.get("at_incident")),
            "first_converged": c.get("first_converged"),
            "warm_cycles": r.get("layout", {}).get("warm_cycles"),
            "judged_cycles": sorted(judged),
            "failing": list(c.get("failing") or []),
            "reason": c.get("reason"),
            "judged": [
                {
                    k: x.get(k)
                    for k in (
                        "cycle",
                        "max_soc_change_ppm",
                        "max_temp_change_mk",
                        "pending_change",
                        "unresolved_change",
                        "bus_violations",
                        "failed",
                    )
                }
                for x in c.get("checks", [])
                if x.get("cycle") in judged
            ],
        }
    return out


def criterion_counts(matrix: Mapping[int, Mapping[str, Mapping]]) -> dict[str, dict]:
    """Per E1 arm: parents, parents converged, and parents failing each criterion."""
    out: dict[str, dict] = {}
    for arm in E1_ARMS:
        cells = [m[arm] for m in matrix.values() if arm in m]
        if not cells:
            continue
        out[arm] = {
            "parents": len(cells),
            "converged": sum(c["at_incident"] for c in cells),
            "failing": {k: sum(k in c["failing"] for c in cells) for k in CRITERIA},
        }
    return out


def contrast_values(
    shares: Mapping[int, Mapping[str, float]], c: Contrast, seeds_: Sequence[int]
) -> np.ndarray:
    return np.array(
        [100.0 * sum(w * shares[s][a] for a, w in c.terms) for s in seeds_], dtype=float
    )


def interval_estimate(
    d: np.ndarray,
    c: Contrast,
    *,
    adjusted: bool,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    note: str = "",
) -> Estimate:
    """Mean paired difference with its 95% percentile bootstrap interval and, when
    ``adjusted``, the 98.33% one with the preregistered reading of it."""
    boot = bootstrap_means(d, resamples, seed)
    nom = percentile_interval(boot, NOMINAL)
    est = float(d.mean())
    out = Estimate(
        name=c.name,
        label=c.label,
        parents=len(d),
        estimate=est,
        nominal=(float(nom[0]), float(nom[1])),
        note=note,
    )
    if adjusted:
        adj = percentile_interval(boot, ADJUSTED)
        lo, hi = float(adj[0]), float(adj[1])
        out.adjusted = (lo, hi)
        out.clears = bool(lo > 0 if c.direction == "positive" else hi < 0)
        out.relevant = bool(
            est >= RELEVANCE_POINTS if c.direction == "positive" else est <= -RELEVANCE_POINTS
        )
    return out


def eligibility(
    dev_rows: Sequence[Mapping] | None, c: Contrast, why_not: str | None = None
) -> tuple[bool, str]:
    """Whether every arm of ``c`` converged on all eight development parents."""
    if why_not:
        return False, why_not
    if dev_rows is None:
        return False, "no development run of this build was given (--dev)"
    matrix = convergence_matrix(dev_rows)
    missing, failed = [], []
    for a in c.arms:
        for s in DEV_SEEDS:
            cell = matrix.get(s, {}).get(a)
            if cell is None:
                missing.append(f"{a}@{s}")
            elif not cell["at_incident"]:
                failed.append(f"{a}@{s} ({', '.join(cell['failing']) or cell['reason']})")
    if missing:
        return False, (
            f"periodic operation not established in development: {len(missing)} of "
            f"{len(c.arms) * DEV_PARENTS} development arms missing ({', '.join(missing[:4])}"
            f"{', ...' if len(missing) > 4 else ''})"
        )
    if failed:
        return False, (
            f"periodic operation not demonstrated in development: {len(failed)} of "
            f"{len(c.arms) * DEV_PARENTS} development arms did not converge "
            f"({'; '.join(failed[:4])}{'; ...' if len(failed) > 4 else ''})"
        )
    return True, f"every arm converged on all {DEV_PARENTS} development parents"


def periodic(
    rows: Sequence[Mapping],
    run: Mapping,
    c: Contrast,
    eligible: tuple[bool, str],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Periodic:
    """One contrast's periodic-state outcome over every assigned parent: never a subset."""
    ok, why = eligible
    base = {"name": c.name, "label": c.label, "eligible": ok, "eligibility": why}
    assigned = [int(s) for s in run.get("seeds", [])]
    arms_ = set(run.get("arms", []))
    not_run = [a for a in c.arms if a not in arms_]
    if not_run:
        return Periodic(**base, status="not run", reason=f"arms outside this run's tier: {not_run}")
    shares = share_table(rows)
    absent = [(s, a) for s in assigned for a in c.arms if a not in shares.get(s, {})]
    if absent:
        return Periodic(
            **base,
            status="incomplete",
            reason=f"{len(absent)} assigned rows missing (first {absent[0][0]} {absent[0][1]})",
        )
    if not ok:
        return Periodic(**base, status="unavailable", reason=why)
    matrix = convergence_matrix(rows)
    failed = [(s, a) for s in assigned for a in c.arms if not matrix[s][a]["at_incident"]]
    if failed:
        arms_failed = sorted({a for _, a in failed})
        return Periodic(
            **base,
            status="unavailable",
            reason=(
                f"{len(failed)} of {len(assigned) * len(c.arms)} arms did not converge "
                f"({', '.join(arms_failed)}); a failed pair makes the periodic contrast "
                "unavailable and no parent is dropped"
            ),
        )
    d = contrast_values(shares, c, assigned)
    est = interval_estimate(d, c, adjusted=True, resamples=resamples, seed=seed)
    return Periodic(
        **base,
        status="verdict" if run.get("split") == "eval" else "development",
        reason=f"every arm converged on all {len(assigned)} assigned parents",
        estimate=est,
    )


def unconditional(
    rows: Sequence[Mapping],
    run: Mapping,
    cs: Sequence[Contrast],
    *,
    adjusted: bool = False,
    label: str = EXPLORATORY_LABEL,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, dict | None]:
    """The paired differences over every assigned parent that has the contrast's arms,
    whatever their convergence: 95% descriptive intervals (98.33% too when ``adjusted``)."""
    shares = share_table(rows)
    assigned = [int(s) for s in run.get("seeds", [])] or sorted(shares)
    out: dict[str, dict | None] = {}
    for c in cs:
        have = [s for s in assigned if all(a in shares.get(s, {}) for a in c.arms)]
        if not have:
            out[c.name] = None
            continue
        missing = len(assigned) - len(have)
        note = label + (f"; {missing} assigned parents missing" if missing else "")
        e = interval_estimate(
            contrast_values(shares, c, have),
            c,
            adjusted=adjusted,
            resamples=resamples,
            seed=seed,
            note=note,
        )
        out[c.name] = asdict(e)
    return out


def verdict(run: Mapping, rows: Sequence[Mapping], outcomes: Mapping[str, Periodic]) -> Verdict:
    """Confirmatory only for the scored run of one clean build; per contrast, a claim only
    where the periodic outcome is a verdict."""
    reasons = []
    if run.get("split") != "eval":
        reasons.append(f"split is {run.get('split')!r}, not the held-out evaluation seeds")
    if not run.get("scored"):
        reasons.append("the run was not made with --scored")
    if run.get("tree_dirty", True):
        reasons.append("the run's tree was not clean")
    if any(r.get("study_status") != "scored" for r in rows):
        reasons.append("some rows are not marked scored")
    if sorted(int(s) for s in run.get("seeds", [])) != list(EVAL_SEEDS):
        reasons.append("the run's parents are not the evaluation namespace")
    reasons.extend(provenance_problems(run, rows))
    if reasons:
        return Verdict(False, "confirmatory verdict refused: " + "; ".join(reasons))
    claims = {}
    for c in CONFIRMATORY:
        o = outcomes[c.name]
        if o.status != "verdict" or o.estimate is None:
            claims[c.name] = f"{o.status}: {o.reason}"
            continue
        e = o.estimate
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
            if e.clears:
                claims[c.name] += "; " + thermal_explanation(rows)[1]
        claims[c.name] += (
            f"; estimate {'reaches' if e.relevant else 'does not reach'} the "
            f"{RELEVANCE_POINTS:g}-point relevance benchmark"
        )
    return Verdict(True, "scored run complete", claims)


def thermal_explanation(rows: Sequence[Mapping]) -> tuple[bool, str]:
    """Ruling F: a thermal explanation of an attenuation additionally needs observed thermal
    service loss or throttling in the tight-cooling periodic arms."""
    tight = [r for r in rows if str(r["arm"]).startswith("E1-tight")]

    def get(r: Mapping, path: Sequence[str]) -> float:
        x: object = r
        for k in path:
            x = x.get(k) if isinstance(x, Mapping) else None
        return float(x) if isinstance(x, (int, float)) else 0.0

    throttle = math.fsum(get(r, DIAGNOSTICS["thermal_throttle_s_island_run"]) for r in tight)
    throttle += math.fsum(get(r, DIAGNOSTICS["throttle_time_island_cut_s"]) for r in tight)
    trips = math.fsum(get(r, DIAGNOSTICS["thermal_trips"]) for r in tight)
    if throttle > 0 or trips > 0:
        return True, (
            f"thermal explanation supported: {throttle:.0f} s of thermal throttling and "
            f"{trips:.0f} thermal trips observed in the tight arms"
        )
    return False, (
        "no thermal explanation: no thermal throttling or thermal trip was observed in the "
        "tight arms"
    )


def mean_by_arm(rows: Iterable[Mapping], path: Sequence[str]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for r in rows:
        v: object = r
        for p in path:
            v = v.get(p) if isinstance(v, Mapping) else None
        if isinstance(v, int | float) and not isinstance(v, bool):
            acc.setdefault(str(r["arm"]), []).append(float(v))
    # An exactly rounded mean (math.fsum): independent of the order of the rows.
    return {a: math.fsum(v) / len(v) for a, v in sorted(acc.items())}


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
    # Time at an energy reserve (any power latch: payload shed, bus safe, discharge cap at
    # level 1 or more) and time thermally throttled, kept apart (section 6 diagnostics).
    "reserve_time_island_cut_s": ("mission", "reserve_time", "island_cut_s"),
    "reserve_time_fleet_incident_s": ("mission", "reserve_time", "fleet_incident_s"),
    "throttle_time_island_cut_s": ("mission", "throttle_time", "island_cut_s"),
    "throttle_time_fleet_incident_s": ("mission", "throttle_time", "fleet_incident_s"),
    # The split scorer's island diagnostics over the whole run: reserve, thermal throttling and
    # other derating (faults, operating modes), separately, and bus-safe entries apart from
    # payload sheds (reserve crossings).
    "reserve_s_island_run": ("diagnostics", "reserve_s"),
    "thermal_throttle_s_island_run": ("diagnostics", "thermal_throttle_s"),
    "derate_s_island_run": ("diagnostics", "derate_s"),
    "reserve_crossings_island": ("diagnostics", "reserve_crossings"),
    "bus_safe_entries_island": ("diagnostics", "bus_safe_entries"),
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


# The power and heat columns of the report's diagnostics table, in order: time at reserve and
# time thermally throttled are separate columns, never summed.
RESOURCE_COLUMNS = (
    ("reserve_time_island_cut_s", "island at reserve in cut, s"),
    ("throttle_time_island_cut_s", "island thermally throttled in cut, s"),
    ("reserve_s_island_run", "island at reserve, run, s"),
    ("thermal_throttle_s_island_run", "island thermally throttled, run, s"),
    ("derate_s_island_run", "island other derating, run, s"),
    ("reserve_crossings_island", "payload sheds"),
    ("bus_safe_entries_island", "bus-safe entries"),
    ("thermal_trips", "thermal trips"),
    ("min_reserve_margin_ppm_island", "min island reserve margin, ppm"),
    ("peak_temp_mk_island", "peak island temperature, mK"),
)


def diagnostics_table(diag: Mapping[str, Mapping[str, float]]) -> str:
    """The power and heat diagnostics, one row per arm (means over parents, simulated)."""
    arms = sorted({a for col, _ in RESOURCE_COLUMNS for a in diag.get(col, {})})
    if not arms:
        return "<p>No diagnostics.</p>"

    def fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:,.1f}"

    head = "<th>Arm</th>" + "".join(f"<th class=num>{escape(t)}</th>" for _, t in RESOURCE_COLUMNS)
    body = "".join(
        f"<tr><td>{escape(a)}</td>"
        + "".join(f"<td class=num>{fmt(diag.get(c, {}).get(a))}</td>" for c, _ in RESOURCE_COLUMNS)
        + "</tr>"
        for a in arms
    )
    return f"<div class=table-wrap><table><tr>{head}</tr>{body}</table></div>"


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
            "island_initial_usable_wh_1.00": lo.get("island_initial_usable_wh"),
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


def cost(timing: Sequence[Mapping], batches: Sequence[Mapping], arms: Sequence[str]) -> dict:
    """Measured cost: CPU seconds and, for arms that ran alone, peak memory per arm; the
    process peak and admitted concurrency of each invocation; and the projection of the
    evaluation run for the run's own selection of arms."""
    out: dict = {"evidence": "measured"}
    per_arm: dict[str, dict] = {}
    for a in sorted({str(x["arm"]) for x in timing}):
        t = [x for x in timing if x["arm"] == a]
        cpu = [float(x["thread_cpu_s"]) for x in t if x.get("thread_cpu_s") is not None]
        solo = [x["solo_peak_rss_mib"] for x in t if x.get("solo_peak_rss_mib") is not None]
        per_arm[a] = {
            "runs": len(t),
            "cpu_s_mean": math.fsum(cpu) / len(cpu) if cpu else None,
            "cpu_s_max": float(np.max(cpu)) if cpu else None,
            "solo_peak_rss_mib_max": float(np.max(solo)) if solo else None,
        }
    out["per_arm"] = per_arm
    rss = [b["peak_rss_mib"] for b in batches if b.get("peak_rss_mib")]
    out["process_peak_rss_mib"] = max(rss) if rss else None
    out["invocations"] = [
        {k: b.get(k) for k in ("workers_requested", "workers_admitted", "per_arm_peak_mib")}
        for b in batches
    ]
    means = {a: v["cpu_s_mean"] for a, v in per_arm.items() if v["cpu_s_mean"] is not None}
    if arms and all(a in means for a in arms):
        per_parent = sum(means[a] for a in arms)
        total = EVAL_PARENTS * per_parent
        out["projection"] = {
            "evidence": "measured cost, projected",
            "arms_per_parent": len(arms),
            "cpu_s_per_parent": per_parent,
            "cpu_s_evaluation": total,
            "core_minutes": total / 60,
            "wall_minutes_ideal": {w: total / w / 60 for w in (2, 8)},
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
        x_label="battery (share of sampled capacity)",
        y_label="split delivery share",
    )
    # The arms as the tables name them: "75% battery", not "battery factor 0.75".
    ch.axes(list(FACTORS), ticks_y, x_fmt=lambda v: f"{round(v * 100)}%")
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
        "Each faint line is one parent across the battery sizes "
        + ", ".join(f"{round(f * 100)}%" for f in FACTORS)
        + " of the sampled capacity; markers are means.",
    )


TRAJECTORY_WHAT = {
    "soc": ("Minimum charge, %", "island minimum charge"),
    "temp": ("Maximum temperature, K", "island maximum temperature"),
}


def trajectory_plot(
    traj: Sequence[Mapping],
    seed: int,
    cooling: str,
    what: str,
    *,
    layout: Mapping | None = None,
    close_up: bool = False,
) -> str:
    """One panel of the battery and temperature trajectory of parent ``seed``: the island's
    minimum charge (``what="soc"``) or maximum temperature (``"temp"``) per battery factor, one
    line per factor in its colour and dash pattern (the page's legend names them; no labels at
    the line ends, which overprinted each other). With the run ``layout`` (a row's
    ``layout``), the cut is shaded and the start of the incident is a dashed vertical line.
    ``close_up`` draws only the last warm-up cycle and the incident."""
    arms = [f"E1-{cooling}-{f:.2f}" for f in FACTORS]
    series = [t for t in traj if int(t["seed"]) == seed and t["arm"] in arms]
    if not series:
        return ""
    t_max = max(x["t_s"] for t in series for x in t["ticks"]) / 3600
    t_min = 0.0
    if close_up:
        ends = [b for t in series for b in (t.get("boundaries_s") or [])[-2:-1]]
        if not ends:
            return ""
        t_min = min(ends) / 3600

    def value(x: Mapping) -> float:
        if what == "soc":
            return min(s for s, _ in x["island"]) / 1e4
        return max(tt for _, tt in x["island"]) / 1000

    lines = []
    for t in sorted(series, key=lambda t: t["arm"]):
        pts = [
            (x["t_s"] / 3600, value(x))
            for x in t["ticks"]
            if x["island"] and x["t_s"] / 3600 >= t_min - 1e-9
        ]
        lines.append((t["arm"], pts))
    if what == "soc":
        yt = [0.0, 25.0, 50.0, 75.0, 100.0]
    else:
        vals = [v for _, pts in lines for _, v in pts]
        yt = nice_ticks(math.floor(min(vals) / 10) * 10, math.ceil(max(vals) / 10) * 10, 4)
    xt = [v for v in nice_ticks(t_min, t_max, 4 if close_up else 6) if t_min <= v <= t_max]
    y_title, name = TRAJECTORY_WHAT[what]
    ch = Chart(
        x_domain=(t_min, t_max),
        y_domain=(yt[0], yt[-1]),
        x_label="time (h)",
        y_label=y_title,
        width=420,
        height=270,
        margin=(32, 16, 46, 58),
    )
    ch.heading(
        f"{cooling.capitalize()} cooling: {name.removeprefix('island ')}"
        + (", close-up" if close_up else "")
    )
    lay = layout or {}
    if lay.get("cut_start_s") is not None and lay.get("cut_end_s") is not None:
        ch.vband(
            max(t_min, lay["cut_start_s"] / 3600),
            min(t_max, lay["cut_end_s"] / 3600),
            "the cut: the island has no route to ground",
            cls="band cut",
        )
    ch.axes(xt, yt, x_fmt=lambda v: f"{v:g}")
    if lay.get("incident_start_s") is not None and t_min <= lay["incident_start_s"] / 3600:
        ch.vline(lay["incident_start_s"] / 3600)
    for arm, pts in lines:
        ch.polyline(pts, FACTORS.index(float(arm[-4:])), f"{arm} ({name})")
    return ch.render(
        f"Battery and temperature trajectory, parent {seed}, E1 {cooling}"
        + (", last cycle and incident" if close_up else ""),
        "One line per battery factor; shaded band: the cut; dashed vertical line: the start "
        "of the incident.",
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


def _ci(x: Sequence[float] | None) -> str:
    return "—" if x is None else f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def _estimate_table(block: Mapping[str, Mapping | None], cs: Sequence[Contrast]) -> str:
    head = (
        "<tr><th>Contrast</th><th class=num>Parents</th><th class=num>Estimate (points)</th>"
        "<th class=num>95% interval</th><th class=num>98.33% interval</th></tr>"
    )
    rows = []
    for c in cs:
        e = block.get(c.name)
        if e is None:
            rows.append(f"<tr><td>{escape(after_24_label(c))}</td><td colspan=4>no rows</td></tr>")
            continue
        rows.append(
            f"<tr><td>{escape(after_24_label(c))}</td><td class=num>{e['parents']}</td>"
            f"<td class=num>{e['estimate']:+.2f}</td><td class=num>{_ci(e['nominal'])}</td>"
            f"<td class=num>{_ci(e.get('adjusted'))}</td></tr>"
        )
    return f"<div class=table-wrap><table>{head}{''.join(rows)}</table></div>"


def _periodic_table(block: Mapping[str, Mapping]) -> str:
    head = (
        "<tr><th>Contrast</th><th>Status</th><th>Why</th><th>Development eligibility</th>"
        "<th class=num>Estimate</th><th class=num>98.33% interval</th>"
        "<th class=num>95% interval</th></tr>"
    )
    rows = []
    for c in CONFIRMATORY:
        p = block[c.name]
        e = p.get("estimate")
        rows.append(
            f"<tr><td>{escape(c.label)}</td><td>{escape(p['status'])}</td>"
            f"<td>{escape(p['reason'])}</td><td>{escape(p['eligibility'])}</td>"
            + (
                f"<td class=num>{e['estimate']:+.2f}</td><td class=num>{_ci(e['adjusted'])}</td>"
                f"<td class=num>{_ci(e['nominal'])}</td>"
                if e
                else "<td colspan=3>—</td>"
            )
            + "</tr>"
        )
    return f"<div class=table-wrap><table>{head}{''.join(rows)}</table></div>"


def service_note(analysis: Mapping) -> str:
    se = analysis.get("service_evidence") or {}
    if se.get("granted"):
        return "Service evidence: G5 passed."
    return f"These blocks are {se.get('reason') or 'not service evidence'}."


def render(analysis: Mapping, figures: Mapping[str, str]) -> str:
    status = analysis["status"]
    v = analysis["verdict"]
    cm = analysis["convergence_matrix"]
    arms_present = [a for a in E1_ARMS if any(a in cm[s] for s in cm)]

    def cell(s: str, a: str) -> str:
        if a not in cm[s]:
            return "missing"
        x = cm[s][a]
        if x["at_incident"]:
            return f"yes (first eligible {x['first_converged']})"
        return "no: " + (", ".join(x["failing"]) or x["reason"] or "")

    cm_rows = "".join(
        f"<tr><td>{s}</td>"
        + "".join(f"<td>{escape(cell(s, a))}</td>" for a in arms_present)
        + "</tr>"
        for s in sorted(cm, key=int)
    )
    counts = analysis["convergence_criteria"]
    count_rows = "".join(
        f"<tr><td>{escape(a)}</td><td class=num>{x['converged']} / {x['parents']}</td>"
        + "".join(f"<td class=num>{x['failing'][k]}</td>" for k in CRITERIA)
        + "</tr>"
        for a, x in counts.items()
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
        + (
            f"<p><strong>{escape(PERIODIC_NOT_DEMONSTRATED)}</strong></p>"
            if mask_all_false(analysis)
            else ""
        )
        + f"<p><span class='ev ev-simulated'>simulated</span> {escape(status)}. "
        "Scripted periodic illumination; synthetic engineering assumptions.</p>"
        f"<p><strong>{escape(v['reason'])}</strong></p>"
        + (f"<ul>{claims}</ul>" if claims else "")
        + "</header>"
        "<section><h2>Periodic-state contrasts</h2>"
        "<p>Eligible only if every arm converged on all eight development parents; a verdict "
        "only if every arm converged on every assigned parent. Parents are never dropped. "
        "98.33% is the three-contrast correction.</p>"
        + _periodic_table(analysis["periodic"])
        + f"<h3>After exactly 24 cycles, every assigned parent ({escape(EXPLORATORY_LABEL)})</h3>"
        + f"<p><strong>{escape(analysis.get('transient_warning', TRANSIENT_WARNING))}.</strong> "
        + escape(service_note(analysis))
        + "</p>"
        + _estimate_table(analysis["unconditional"], CONFIRMATORY)
        + "<h3>Cold-start sensitivities (not averaged into the periodic outcome)</h3>"
        + _estimate_table(analysis["sensitivity"], SENSITIVITY)
        + "</section><section><h2>Figures</h2>"
        + "".join(f"<figure>{svg}</figure>" for svg in figures.values() if svg)
        + "</section><section><h2>Convergence</h2>"
        + f"<p>{escape(ONE_HISTORY)}</p><div class=table-wrap><table><tr>"
        "<th>Arm</th><th class=num>Converged</th>"
        + "".join(f"<th class=num>{k}</th>" for k in CRITERIA)
        + f"</tr>{count_rows}</table></div>"
        "<div class=table-wrap><table><tr><th>Parent</th>"
        + "".join(f"<th>{escape(a)}</th>" for a in arms_present)
        + f"</tr>{cm_rows}</table></div></section>"
        "<section><h2>Power and heat diagnostics <span class='ev ev-simulated'>simulated</span>"
        "</h2><p>Mean over parents per arm. Time at reserve counts any power latch holding the "
        "payload off (payload shed, bus safe, discharge cap at level 1 or more), once per node; "
        "time thermally throttled and other derating are separate.</p>"
        + diagnostics_table(analysis["diagnostics"])
        + "</section>"
        "<section><h2>Asset-level examples</h2><pre>"
        + escape(json.dumps(analysis["examples"], indent=1))
        + "</pre></section>"
        "<section><h2>Cost <span class='ev ev-measured'>measured</span></h2><pre>"
        + cost_txt
        + "</pre></section></main></body></html>"
    )


def canonical(items: Iterable[Mapping]) -> list:
    """Rows (or trajectories, timing lines) in canonical (seed, arm) order, stable: every
    aggregate of the analysis is computed in this order, whatever order the arms finished in,
    so a resumed run and an uninterrupted one give the same numbers to the last bit."""
    return sorted(items, key=lambda r: (int(r["seed"]), str(r["arm"])))


def _load(directory: Path) -> tuple[dict, list[dict]]:
    rows = canonical(read_jsonl(directory / "rows.jsonl"))
    if not rows:
        raise MissionInputError(f"{directory}: no rows.jsonl")
    run_path = directory / "run.json"
    run = json.loads(run_path.read_text()) if run_path.exists() else {}
    return run, rows


def _same_build(a: Mapping, b: Mapping) -> bool:
    """Two fingerprints of one build, whatever their split."""
    strip = ("split", "scored")
    fa, fb = a.get("fingerprint") or {}, b.get("fingerprint") or {}
    return bool(fa) and {k: v for k, v in fa.items() if k not in strip} == {
        k: v for k, v in fb.items() if k not in strip
    }


class MaskError(ValueError):
    """The development run cannot be locked as the eligibility mask."""


def _file_sha(path: Path) -> str | None:
    return _sha256(path) if path.exists() else None


def mask_problems(run: Mapping, rows: Sequence[Mapping]) -> list[str]:
    """Why a development run is not the ruling-F eight-parent test: it must be one run of
    precisely mission_dev 500000-500007 with all twelve arms per parent, every row present,
    and each periodic arm judged at cycles 22, 23 and 24 after 24 warm-up cycles."""
    out = list(provenance_problems(run, rows))
    if run.get("split") != "dev":
        out.append(f"split is {run.get('split')!r}, not dev")
    if sorted(int(s) for s in run.get("seeds", [])) != sorted(DEV_SEEDS):
        out.append("the run's parents are not precisely the mission_dev parents")
    if sorted(run.get("arms", [])) != sorted(ALL_ARMS):
        out.append("the run does not hold all twelve arms per parent")
    have = {(int(r["seed"]), str(r["arm"])) for r in rows}
    absent = [(s, a) for s in DEV_SEEDS for a in ALL_ARMS if (s, a) not in have]
    if absent:
        out.append(f"{len(absent)} of {DEV_PARENTS * len(ALL_ARMS)} development rows missing")
    for r in rows:
        if not str(r["arm"]).startswith("E1"):
            continue
        warm = (r.get("layout") or {}).get("warm_cycles")
        judged = sorted((r.get("convergence") or {}).get("judged_cycles") or [])
        if warm != WARM_CYCLES or judged != JUDGED_CYCLES:
            out.append(
                f"{r['arm']}@{r['seed']} was judged at cycles {judged} after {warm} warm-up "
                f"cycles, not {JUDGED_CYCLES} after {WARM_CYCLES}"
            )
            break
    return out


def lock_mask(dev_dir: Path, *, now: str | None = None, binary: Path | None = None) -> dict:
    """Lock the per-contrast eligibility mask from the complete development run (ruling F).
    An existing lock of the same rows is returned unchanged; a relock over other rows can only
    withdraw eligibility (a contrast that failed stays failed). With ``binary`` (the
    ``oal-mission`` this tree builds) the run must have been made by that binary: a prebuilt
    binary of another build never locks this tree's mask."""
    import time

    dev_dir = Path(dev_dir)
    run, rows = _load(dev_dir)
    problems = mask_problems(run, rows)
    if binary is not None:
        ran = (run.get("fingerprint") or {}).get("binary_sha256")
        if ran != _sha256(Path(binary)):
            problems.append(
                f"the run was made by oal-mission {str(ran)[:12]}, not by this tree's build "
                f"{_sha256(Path(binary))[:12]} (unset OAL_BIN and rerun run_e.sh dev)"
            )
    if problems:
        raise MaskError("cannot lock the eligibility mask: " + "; ".join(problems))
    rows_sha = _sha256(dev_dir / "rows.jsonl")
    traj_sha = _file_sha(dev_dir / "trajectories.jsonl")
    if traj_sha is None:
        raise MaskError("cannot lock the eligibility mask: the development trajectories are absent")
    path = dev_dir / MASK_FILE
    old = json.loads(path.read_text()) if path.exists() else None
    if old is not None and old.get("rows_sha256") == rows_sha:
        return old
    matrix = convergence_matrix(rows)
    mask, reasons = {}, {}
    for c in CONFIRMATORY:
        ok, why = eligibility(rows, c)
        if old is not None and not old.get("mask", {}).get(c.name, False) and ok:
            ok, why = (
                False,
                (
                    "failed in an earlier locked development test; a failed contrast loses its "
                    "periodic claim permanently for this run"
                ),
            )
        mask[c.name], reasons[c.name] = ok, why
    record = {
        "schema": MASK_SCHEMA,
        "evidence": "simulated",
        "locked_utc": now or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rule": "ruling F: every arm of the contrast passes at cycles 22, 23 and 24 on all "
        "eight development parents",
        "mask": mask,
        "reasons": reasons,
        "confidence": {"adjusted": ADJUSTED, "nominal": NOMINAL},
        "fingerprint": run.get("fingerprint"),
        "revision": run.get("revision"),
        "convergence": run.get("convergence"),
        "seeds": sorted(int(s) for s in run.get("seeds", [])),
        "arms": list(ALL_ARMS),
        "rows_sha256": rows_sha,
        "trajectories_sha256": traj_sha,
        "run_json_sha256": _file_sha(dev_dir / "run.json"),
        "convergence_matrix": {str(k): x for k, x in sorted(matrix.items())},
        "convergence_criteria": criterion_counts(matrix),
        "previous": None if old is None else {k: old.get(k) for k in ("mask", "rows_sha256")},
        "note": "an all-false mask is valid: it permits the finite-duration and cold-start "
        "descriptions only",
    }
    write_atomic(path, json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def read_mask(dev_dir: Path | None, run: Mapping | None = None) -> tuple[dict | None, str | None]:
    """The locked mask of ``dev_dir`` and why it cannot be used (None when it can): absent,
    another schema, stale against the development rows or trajectories it was locked from, or
    of another build than ``run``."""
    if dev_dir is None:
        return None, "no development run of this build was given (--dev)"
    path = Path(dev_dir) / MASK_FILE
    if not path.exists():
        return None, "no locked eligibility mask (ruling F: lock it before mission evaluation)"
    try:
        m = json.loads(path.read_text())
    except ValueError:
        return None, "the eligibility mask is not valid JSON"
    if m.get("schema") != MASK_SCHEMA or set(m.get("mask", {})) != {c.name for c in CONFIRMATORY}:
        return None, f"the eligibility mask is not {MASK_SCHEMA} with all three contrasts"
    if m.get("rows_sha256") != _file_sha(Path(dev_dir) / "rows.jsonl"):
        return None, "the eligibility mask is stale: the development rows changed after the lock"
    if m.get("trajectories_sha256") != _file_sha(Path(dev_dir) / "trajectories.jsonl"):
        return None, "the eligibility mask is stale: the development trajectories changed"
    if run is not None and not _same_build({"fingerprint": m.get("fingerprint")}, run):
        return None, "the eligibility mask is not of this build (fingerprints differ)"
    return m, None


def service_evidence(directory: Path, split: str) -> tuple[bool, str]:
    """Whether the 24-cycle and cold-start blocks may be read as service evidence: only for an
    evaluation run whose program gates record G5 passed (ruling F) on the frozen build: a
    complete gates record bound to the evaluation freeze record (its fingerprint and native
    module), as the program's report and run_all.sh read it."""
    if split == "dev":
        return False, "development run: diagnostics only"
    program = Path(directory).parent.parent
    try:
        rec = json.loads((program / "gates.json").read_text())
        g5 = rec["gates"]["G5"]["status"]
    except (OSError, ValueError, KeyError, TypeError):
        return False, "not service evidence: no G5 record (physics, isolation and custody)"
    try:
        freeze = json.loads((program / "freeze.json").read_text())
    except (OSError, ValueError):
        freeze = None
    if not isinstance(freeze, dict) or not freeze.get("fingerprint"):
        return False, "not service evidence: no evaluation freeze record for the G5 record"
    bound = (
        rec.get("complete") is True
        and rec.get("freeze_fingerprint") == freeze["fingerprint"]
        and rec.get("native_module_sha256") == freeze.get("native_module_sha256")
    )
    if not bound:
        return False, "not service evidence: the G5 record is not a complete record of this freeze"
    if g5 != "passed":
        return False, f"not service evidence: G5 (physics, isolation and custody) is {g5}"
    return True, "G5 passed"


def analyse(
    directory: Path,
    *,
    dev: Path | None = None,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict:
    import time

    started = time.perf_counter()
    run, rows = _load(directory)
    split = run.get("split", "unknown")
    problems = provenance_problems(run, rows)
    # Development eligibility: a development analysis reads itself; any other reads the
    # development run of the same build.
    # Ruling F: any analysis other than a development one reads only the locked mask.
    dev_rows: list[dict] | None
    why_not = None
    mask: dict | None = None
    if split == "dev" and dev is None:
        dev_rows = rows
        if problems:
            why_not = "the development rows are of mixed provenance: " + "; ".join(problems)
        eligible = {c.name: eligibility(dev_rows, c, why_not) for c in CONFIRMATORY}
    else:
        mask, why_not = read_mask(dev, run)
        if why_not is None and dev is not None:
            dev_run, dev_rows = _load(dev)
            dev_problems = provenance_problems(dev_run, dev_rows)
            if dev_problems:
                why_not = "the development run is not one run: " + "; ".join(dev_problems)
            elif not _same_build(dev_run, run):
                why_not = "the development run is not of this build (fingerprints differ)"
        eligible = {
            c.name: (False, why_not)
            if why_not
            else (bool(mask["mask"][c.name]), "locked mask: " + mask["reasons"][c.name])
            for c in CONFIRMATORY
        }
    outcomes = {
        c.name: periodic(rows, run, c, eligible[c.name], resamples=resamples, seed=seed)
        for c in CONFIRMATORY
    }
    service, service_why = service_evidence(directory, split)
    v = verdict(run, rows, outcomes)
    status = (
        "scored evaluation run"
        if v.confirmatory
        else f"{'development' if split == 'dev' else split} run, not confirmatory"
    )
    matrix = convergence_matrix(rows)
    diag = diagnostics(rows)
    analysis = {
        "experiment": "E",
        "protocol": "OAL-CPU-01 section 6, amendment 7",
        "evidence": "simulated",
        "status": status,
        "split": split,
        "provenance_problems": problems,
        "bootstrap": {
            "resamples": resamples,
            "generator": "PCG64",
            "seed": seed,
            "adjusted": ADJUSTED,
            "adjusted_note": "three-contrast correction, kept even when one contrast runs",
        },
        "verdict": asdict(v),
        "periodic": {k: asdict(o) for k, o in outcomes.items()},
        "unconditional": unconditional(rows, run, CONFIRMATORY, resamples=resamples, seed=seed),
        "unconditional_label": EXPLORATORY_LABEL,
        "transient_warning": TRANSIENT_WARNING,
        "service_evidence": {"granted": service, "reason": service_why},
        "eligibility_mask": None
        if mask is None
        else {k: mask.get(k) for k in ("mask", "locked_utc", "rows_sha256")},
        "thermal_explanation": dict(zip(("observed", "reason"), thermal_explanation(rows))),
        "sensitivity": unconditional(
            rows,
            run,
            SENSITIVITY,
            adjusted=True,
            label="cold-start sensitivity over every assigned parent",
            resamples=resamples,
            seed=seed,
        ),
        "convergence_matrix": {str(k): x for k, x in sorted(matrix.items())},
        "convergence_criteria": criterion_counts(matrix),
        "diagnostics": diag,
        "examples": asset_examples(rows),
        "cost": cost(
            read_jsonl(directory / "timing.jsonl"),
            read_jsonl(directory / "batches.jsonl"),
            list(run.get("arms", [])),
        ),
        "run": {
            k: run.get(k)
            for k in (
                "revision",
                "fingerprint",
                "selection",
                "tier",
                "config_digest",
                "placement",
                "placement_source",
                "warm_ladder",
                "convergence",
                "split",
                "scored",
            )
        },
        "development_run": None if dev is None else str(dev),
        # The rows this analysis was computed from (and the development rows its eligibility
        # read) and the freeze its run is bound to.
        **analysis_binding(directory / "rows.jsonl", directory),
        "development_rows_sha256": None if dev is None else _sha256(dev / "rows.jsonl"),
    }
    traj = last_by_key(read_jsonl(directory / "trajectories.jsonl"))
    shares = share_table(rows)
    first = min(shares) if shares else None
    figures = {
        "storage_nominal": storage_plot(shares, "nominal"),
        "storage_tight": storage_plot(shares, "tight"),
        "soc": trajectory_plot(traj, first, "nominal", "soc") if first is not None else "",
        "temp": trajectory_plot(traj, first, "tight", "temp") if first is not None else "",
        "bottleneck": bottleneck_plot(diag),
    }
    # The serial analysis time, a measured cost the plan reads (ruling E's launch calculation).
    analysis["cost"]["analysis_wall_s"] = round(time.perf_counter() - started, 3)
    (directory / "analysis.json").write_text(json.dumps(analysis, indent=1, sort_keys=True))
    (directory / "report.html").write_text(render(analysis, figures))
    return analysis


def summary(a: Mapping) -> str:
    lines = [f"Experiment E ({a['status']}; evidence: simulated)", a["verdict"]["reason"]]
    lines.append("-- periodic-state contrasts")
    for c in CONFIRMATORY:
        p = a["periodic"][c.name]
        e = p.get("estimate")
        tail = (
            f": {e['estimate']:+.2f} pts, 98.33% {_ci(e['adjusted'])}, 95% {_ci(e['nominal'])}, "
            f"n={e['parents']}"
            if e
            else ""
        )
        lines.append(f"{c.label}: {p['status']} ({p['reason']}){tail}")
    lines.append(f"-- {EXPLORATORY_LABEL}")
    lines.append(f"   {a.get('transient_warning', TRANSIENT_WARNING)}. {service_note(a)}")
    for c in CONFIRMATORY:
        e = a["unconditional"].get(c.name)
        if e is None:
            lines.append(f"{after_24_label(c)}: no rows")
            continue
        lines.append(
            f"{after_24_label(c)}: {e['estimate']:+.2f} pts, 95% {_ci(e['nominal'])}, "
            f"n={e['parents']}"
        )
    lines.append("-- convergence (converged / parents; failing criteria)")
    for arm, x in a["convergence_criteria"].items():
        fails = ", ".join(f"{k} {n}" for k, n in x["failing"].items() if n)
        lines.append(f"{arm}: {x['converged']} / {x['parents']}{'; ' + fails if fails else ''}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("directory", type=Path)
    p.add_argument(
        "--dev",
        type=Path,
        default=None,
        help="the development run of the same build (required for periodic eligibility)",
    )
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--lock-mask",
        action="store_true",
        help="lock the eligibility mask of this complete development run (ruling F)",
    )
    p.add_argument(
        "--check-mask",
        action="store_true",
        help="exit 2 unless this development directory holds a valid, current locked mask "
        "of a clean tree (and of --binary and --revision, when given)",
    )
    p.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="the oal-mission the lock must match (--check-mask), or that must have made the "
        "development run (--lock-mask)",
    )
    p.add_argument("--revision", default=None, help="the commit the lock must match")
    args = p.parse_args(argv)
    if args.lock_mask:
        try:
            m = lock_mask(args.directory, binary=args.binary)
        except MaskError as e:
            print(e, file=sys.stderr)
            return 2
        print(f"eligibility mask locked {m['locked_utc']}: {json.dumps(m['mask'])}")
        return 0
    if args.check_mask:
        m, why = read_mask(args.directory)
        fp = (m or {}).get("fingerprint") or {}
        if why is None and fp.get("tree_dirty", True):
            why = "the eligibility mask was locked from a dirty tree"
        if why is None and args.revision and fp.get("revision") != args.revision:
            why = f"the eligibility mask is of revision {fp.get('revision')}, not {args.revision}"
        if why is None and args.binary and fp.get("binary_sha256") != _sha256(args.binary):
            why = "the eligibility mask is not of this oal-mission build (binary differs)"
        if why:
            print(f"mission evaluation refused: {why}", file=sys.stderr)
            return 2
        print(f"eligibility mask locked {m['locked_utc']}: {json.dumps(m['mask'])}")
        return 0
    try:
        a = analyse(args.directory, dev=args.dev, resamples=args.resamples, seed=args.seed)
    except MissionInputError as e:
        print(f"mission analysis refused: {e}", file=sys.stderr)
        return 2
    print(summary(a))
    print(f"wrote {args.directory / 'analysis.json'} and {args.directory / 'report.html'}")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import e_mission as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
