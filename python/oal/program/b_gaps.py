"""Experiment B analysis: lost-receipt communication-gap endurance (OAL-CPU-01, section 3).

Reads the rows written by ``oal gaps run`` (one JSON line per episode) and produces:

- **Table B1**: every cell's success count, denominator, simultaneous bounds, component
  failures, review demand and duplicate effort (CSV, Markdown and HTML).
- **Figure B1**: fixed-deadline panels, one per workload and relay regime, one curve per
  policy, the 95% target and a marker at the end of each demonstrated range (SVG).
- **Figure B2**: the same for return-aligned deadlines (SVG).
- **Figure B3**: failure causes by gap, one figure per deadline mode (B3a fixed, B3b
  return-aligned); only causes that failed some parent are drawn, the others are named.
  A failed parent may count under several causes.
- The longest demonstrated gap per policy, workload, relay and deadline mode
  (:func:`demonstrated_range`).
- The exact planning checks of the protocol and the statement of what is not licensed.

A **cell** is one (policy, workload, relay, deadline mode, gap); there are
4 x 2 x 2 x 2 x 6 = 192. Each cell gets a two-sided exact Clopper-Pearson interval at
familywise confidence 0.95 with Bonferroni family size 192
(:func:`oal.stats.gaps.simultaneous_bands`). The range rule (:func:`demonstrated_range`)
walks each policy x workload x relay x deadline mode from gap zero and stops permanently at
the first cell that does not pass; a passing cell has its lower bound at or above 0.95 and at
least 627 successes of all 640 held-out parents. If gap zero fails the curve has no
demonstrated range; if only gap zero passes it is demonstrated at 0 minutes only. Durations
that were not tested are never classified.

Development parents (seeds 200,000-200,029) are for integration and timing only. Their output
is labelled as development throughout and is not a result of the study.

Usage::

    python -m oal.program.b_gaps ROWS.jsonl --out DIR [--allow-incomplete]
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from oal.program import seeds as seed_registry
from oal.program.freeze import analysis_binding
from oal.report.svg import text_width
from oal.stats.gaps import (
    DEMONSTRATED,
    NOT_DEMONSTRATED,
    GapRange,
    clopper_pearson_interval,
    simultaneous_bands,
)

PROTOCOL = "OAL-CPU-01 section 3 (Experiment B)"
POLICIES = ("trust", "retry_immediately", "query_first", "query_deadline")
POLICY_LABELS = {
    "trust": "Trust",
    "retry_immediately": "Retry immediately",
    "query_first": "Query first",
    "query_deadline": "Query with deadline",
}
WORKLOADS = ("light", "heavy")
RELAYS = ("reserved", "shared")
MODES = ("fixed", "next_return")
MODE_LABELS = {"fixed": "fixed deadlines", "next_return": "return-aligned deadlines"}
GAPS = (0.0, 10.0, 30.0, 60.0, 120.0, 240.0)
REASONS = (
    "service_floor",
    "job42_deadline",
    "recovery_unverified",
    "hard_violation",
    "missed_review",
    "human_action",
)
FAMILY_SIZE = 192
CONFIDENCE = 0.95
TARGET = 0.95
# A passing cell has at least this many successes of all the held-out parents: 627 of 640 is
# the smallest count whose simultaneous lower bound clears the target (planning rows below).
PASS_TRIALS = 640
PASS_SUCCESSES = 627
# The parents come from the seed registry (experiments/program/seeds.toml), the one source of
# truth for every namespace; the generator compiles the same file in.
_REGISTRY = seed_registry.load()


def _namespace(name: str) -> range:
    s = seed_registry.expand(_REGISTRY, name)
    return range(int(s[0]), int(s[-1]) + 1)


DEV_SEEDS = _namespace("incident_dev")
EVAL_SEEDS = _namespace("incident_eval")
DEV_PARENTS = len(DEV_SEEDS)
EVAL_PARENTS = len(EVAL_SEEDS)

# The exact planning table of the protocol: (successes, trials, family size) -> published
# simultaneous lower bound, to the published precision.
PLANNING = (
    (640, 640, FAMILY_SIZE, 0.9861, True),
    (627, 640, FAMILY_SIZE, 0.9509, True),
    (626, 640, FAMILY_SIZE, 0.9486, False),
    (30, 30, 6, 0.833, False),
)

NOT_LICENSED = (
    "Evidence: simulated endurance under specified fault injections, in one randomized "
    "simulated world (protocol OAL-CPU-01, section 3). These results do not establish a "
    "general maximum safe blackout duration, real-world reliability, human labour savings, "
    "an outage distribution, flight certification or performance between the six tested "
    "durations (0, 10, 30, 60, 120 and 240 minutes); untested durations stay unclassified. "
    "A gap outside a demonstrated range means insufficient demonstration at the 95% target, "
    "not that the true success probability is below 95%. An apparent difference between two "
    "policies' ranges does not by itself establish that one policy is better. "
    "Return-aligned survivability curves are not service curves and are reported separately "
    "from the fixed-deadline curves, which are the principal result."
)

REQUIRED = (
    "policy",
    "workload",
    "regime",
    "seed",
    "seed_split",
    "gap_minutes",
    "deadline_mode",
    "success",
    "failure_reasons",
    "required_reviews",
    "missed_reviews",
    "review_requests",
    "duplicate_worker_min",
    "extra_copies",
)

# Categorical slots 1-6 of the validated reference palette, fixed order. Each colour is the
# report page's CSS variable (light, dark and print schemes) with the light value as fallback
# for the file on its own.
_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
SERIES = tuple(f"var(--s{i + 1},{c})" for i, c in enumerate(_LIGHT))
MARKERS = ("circle", "square", "triangle", "diamond", "cross", "bar")
TEXT, TEXT_2 = "var(--ink,#191919)", "var(--ink2,#666666)"
GRID, SURFACE = "var(--grid,#e7e7e7)", "var(--surface,#ffffff)"
# Font sizes of the figures, in drawing units: a two-panel figure is drawn at full size on a
# desktop page, so these are pixels there (at least 12).
TICK, NOTE = 12, 12.5
# Plain names of the failure causes (protocol section 3, success definition).
REASON_LABELS = {
    "service_floor": "Under 90% of value on time",
    "job42_deadline": "Job 42 late",
    "recovery_unverified": "Recovery not verified in 60 min",
    "hard_violation": "Hard violation",
    "missed_review": "Required review missed",
    "human_action": "Human action",
}


# ----- loading ---------------------------------------------------------------------------


def load_rows(path: str | Path) -> list[dict]:
    """Read ``oal gaps run`` rows. A final line cut short by an interrupted write is skipped."""
    rows = []
    lines = Path(path).read_text().splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise ValueError(f"{path}:{i + 1}: not JSON") from None
        missing = [c for c in REQUIRED if c not in row]
        if missing:
            raise ValueError(f"{path}:{i + 1}: missing columns {missing}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def split_of(rows: Sequence[dict]) -> str:
    """``dev`` or ``eval``; mixing the two namespaces in one analysis is refused."""
    splits = {r["seed_split"] for r in rows}
    if len(splits) != 1:
        raise ValueError(f"rows mix seed splits {sorted(splits)}")
    split = splits.pop()
    allowed = DEV_SEEDS if split == "dev" else EVAL_SEEDS if split == "eval" else None
    if allowed is None:
        raise ValueError(f"unknown seed split {split!r}")
    stray = sorted({int(r["seed"]) for r in rows if int(r["seed"]) not in allowed})
    if stray:
        raise ValueError(f"seeds outside the {split} namespace: {stray[:5]}")
    return split


Key = tuple[str, str, str, str, float]  # policy, workload, relay, mode, gap


def cell_key(r: dict) -> Key:
    return (r["policy"], r["workload"], r["regime"], r["deadline_mode"], float(r["gap_minutes"]))


@dataclass
class Completeness:
    """Pairing check: every parent of a (workload, relay) must appear in all 48 of its
    policy-mode-gap cells exactly once."""

    complete: bool
    parents: dict[tuple[str, str], int]
    incomplete: dict[tuple[str, str], list[int]]
    duplicates: list[tuple]
    missing_cells: list[Key]

    def describe(self) -> str:
        if self.complete:
            n = sorted(set(self.parents.values()))
            return f"complete: every cell has the same parents ({n} per workload/relay)"
        parts = []
        if self.duplicates:
            parts.append(f"{len(self.duplicates)} duplicate rows")
        for k, seeds in sorted(self.incomplete.items()):
            parts.append(f"{k[0]}/{k[1]}: {len(seeds)} incomplete parents, e.g. {seeds[:3]}")
        if self.missing_cells:
            parts.append(f"{len(self.missing_cells)} of {FAMILY_SIZE} cells have no rows")
        return "incomplete: " + "; ".join(parts)


def completeness(rows: Sequence[dict]) -> Completeness:
    seen: dict[tuple, int] = defaultdict(int)
    by_parent: dict[tuple[str, str, int], set] = defaultdict(set)
    for r in rows:
        k = cell_key(r)
        seen[(*k, int(r["seed"]))] += 1
        by_parent[(r["workload"], r["regime"], int(r["seed"]))].add((k[0], k[3], k[4]))
    full = {(p, m, g) for p in POLICIES for m in MODES for g in GAPS}
    parents: dict[tuple[str, str], int] = defaultdict(int)
    incomplete: dict[tuple[str, str], list[int]] = defaultdict(list)
    for (w, rel, seed), cells in sorted(by_parent.items()):
        if cells == full:
            parents[(w, rel)] += 1
        else:
            incomplete[(w, rel)].append(seed)
    present = {k[:5] for k in seen}
    missing = [
        (p, w, rel, m, g)
        for p in POLICIES
        for w in WORKLOADS
        for rel in RELAYS
        for m in MODES
        for g in GAPS
        if (p, w, rel, m, g) not in present
    ]
    dups = [k for k, n in seen.items() if n > 1]
    equal = len(set(parents.values())) <= 1
    ok = not incomplete and not dups and not missing and equal
    return Completeness(ok, dict(parents), dict(incomplete), dups, missing)


# ----- statistics -----------------------------------------------------------------------


@dataclass
class Cell:
    policy: str
    workload: str
    relay: str
    mode: str
    gap: float
    successes: int
    trials: int
    rate: float
    lower: float
    upper: float
    clears: bool
    status: str = ""
    reasons: dict[str, int] = field(default_factory=dict)
    failed: int = 0
    multi_cause: int = 0
    required_reviews: int = 0
    missed_reviews: int = 0
    review_requests: int = 0
    duplicate_worker_min_mean: float = 0.0
    duplicate_worker_min_total: float = 0.0
    extra_copies: int = 0


@dataclass
class Curve:
    policy: str
    workload: str
    relay: str
    mode: str
    range: GapRange
    cells: list[Cell]


def analyse(rows: Sequence[dict]) -> tuple[list[Cell], list[Curve]]:
    """Cells with family-size-192 bands, and the range rule per policy/workload/relay/mode."""
    groups: dict[Key, list[dict]] = defaultdict(list)
    for r in rows:
        groups[cell_key(r)].append(r)
    cells: list[Cell] = []
    curves: list[Curve] = []
    for p in POLICIES:
        for w in WORKLOADS:
            for rel in RELAYS:
                for m in MODES:
                    gaps = [g for g in GAPS if (p, w, rel, m, g) in groups]
                    if not gaps:
                        continue
                    rs = [groups[(p, w, rel, m, g)] for g in gaps]
                    k = np.array([sum(bool(x["success"]) for x in grp) for grp in rs], float)
                    n = np.array([len(grp) for grp in rs], float)
                    bands = simultaneous_bands(
                        np.array(gaps), k, n, CONFIDENCE, family_size=FAMILY_SIZE
                    )
                    rng = demonstrated_range(bands.gaps, bands.successes, bands.trials, bands.lower)
                    row_cells = []
                    for i, g in enumerate(bands.gaps.tolist()):
                        grp = groups[(p, w, rel, m, g)]
                        reasons = {x: 0 for x in REASONS}
                        multi = 0
                        for x in grp:
                            rs_ = list(x["failure_reasons"])
                            multi += len(rs_) > 1
                            for reason in rs_:
                                reasons[reason] = reasons.get(reason, 0) + 1
                        dup = [float(x["duplicate_worker_min"]) for x in grp]
                        c = Cell(
                            policy=p,
                            workload=w,
                            relay=rel,
                            mode=m,
                            gap=g,
                            successes=int(bands.successes[i]),
                            trials=int(bands.trials[i]),
                            rate=float(bands.rate[i]),
                            lower=float(bands.lower[i]),
                            upper=float(bands.upper[i]),
                            clears=bool(bands.lower[i] >= TARGET),
                            status=rng.classify(g),
                            reasons=reasons,
                            failed=sum(not x["success"] for x in grp),
                            multi_cause=multi,
                            required_reviews=sum(int(x["required_reviews"]) for x in grp),
                            missed_reviews=sum(int(x["missed_reviews"]) for x in grp),
                            review_requests=sum(int(x["review_requests"]) for x in grp),
                            duplicate_worker_min_mean=float(np.mean(dup)),
                            duplicate_worker_min_total=float(np.sum(dup)),
                            extra_copies=sum(int(x["extra_copies"]) for x in grp),
                        )
                        row_cells.append(c)
                    cells.extend(row_cells)
                    curves.append(Curve(p, w, rel, m, rng, row_cells))
    return cells, curves


def passes(successes: int, trials: int, lower: float) -> bool:
    """A cell passes when its simultaneous lower bound clears the target with at least
    627 successes of all 640 held-out parents. A smaller or partial cell never passes."""
    return (
        int(trials) == PASS_TRIALS and int(successes) >= PASS_SUCCESSES and float(lower) >= TARGET
    )


def demonstrated_range(
    gaps: Sequence[float], successes: Sequence[int], trials: Sequence[int], lower: Sequence[float]
) -> GapRange:
    """The range rule for one policy x workload x relay x deadline mode.

    The walk starts at gap zero and stops permanently at the first tested gap whose cell
    does not pass (:func:`passes`); later gaps are ``not demonstrated`` even if they pass.
    If gap zero was not tested or fails there is no demonstrated range (``longest`` is
    ``None``). Only tested gaps are in ``status``: any other duration classifies as
    unclassified.
    """
    g = [float(x) for x in gaps]
    if not (len(g) == len(successes) == len(trials) == len(lower)):
        raise ValueError("gaps, successes, trials and lower must have equal lengths")
    order = sorted(range(len(g)), key=lambda i: g[i])
    tested = tuple(g[i] for i in order)
    status: dict[float, str] = {}
    if not order:
        return GapRange(None, status, "no tested gaps", tested)
    if tested[0] != 0.0:
        for x in tested:
            status[x] = NOT_DEMONSTRATED
        return GapRange(None, status, "gap 0 was not tested", tested)
    longest = None
    reason = "every tested gap passes"
    stopped = False
    for i in order:
        x, k, n, lo = g[i], int(successes[i]), int(trials[i]), float(lower[i])
        if not stopped and passes(k, n, lo):
            status[x] = DEMONSTRATED
            longest = x
            continue
        if not stopped:
            why = (
                f"{k}/{n} with lower bound {lo:.4f}"
                + (f" < target {TARGET}" if lo < TARGET else "")
                + (
                    f", fewer than {PASS_SUCCESSES}/{PASS_TRIALS}"
                    if n != PASS_TRIALS or k < PASS_SUCCESSES
                    else ""
                )
            )
            reason = (
                f"gap {x:g} does not pass ({why})"
                if longest is not None
                else f"gap 0 does not pass ({why})"
            )
            stopped = True
        status[x] = NOT_DEMONSTRATED
    return GapRange(longest, status, reason, tested)


def range_statement(r: GapRange) -> str:
    """The printed verdict of one curve."""
    if r.longest is None:
        return "no demonstrated range"
    if r.longest == 0.0:
        return "0 minutes only"
    return f"demonstrated from 0 to {r.longest:g} minutes"


def lower_bound(k: int, n: int, family_size: int = FAMILY_SIZE) -> float:
    """Simultaneous lower bound Beta^-1(0.05 / (2 m); k, n - k + 1)."""
    lo, _ = clopper_pearson_interval(k, n, 1 - (1 - CONFIDENCE) / family_size)
    return float(lo)


def planning_checks() -> list[dict]:
    """Recompute the protocol's planning rows; each must match its published value."""
    out = []
    for k, n, m, published, clears in PLANNING:
        lo = lower_bound(k, n, m)
        digits = len(str(published).split(".")[1])
        out.append(
            {
                "successes": k,
                "trials": n,
                "family_size": m,
                "lower": lo,
                "published": published,
                "matches": round(lo, digits) == published,
                "clears_95": lo >= TARGET,
                "published_clears": clears,
            }
        )
    return out


# ----- outputs ----------------------------------------------------------------------------


def _label(split: str) -> str:
    if split == "dev":
        return (
            "DEVELOPMENT PARENTS (30 per cell; integration and timing only; simulated). "
            "Not a result of the study: 30/30 cannot clear the 95% target at family size 192."
        )
    return "Held-out evaluation parents (640 per cell; simulated)."


TABLE_COLUMNS = (
    "policy",
    "workload",
    "relay",
    "deadline_mode",
    "gap_minutes",
    "successes",
    "trials",
    "rate",
    "lower",
    "upper",
    "clears_95",
    "range_status",
    "failed",
    *(f"fail_{r}" for r in REASONS),
    "failed_multi_cause",
    "required_reviews",
    "missed_reviews",
    "review_requests",
    "duplicate_worker_min_mean",
    "duplicate_worker_min_total",
    "extra_copies",
)


def table_rows(cells: Iterable[Cell]) -> list[dict]:
    out = []
    for c in cells:
        out.append(
            {
                "policy": c.policy,
                "workload": c.workload,
                "relay": c.relay,
                "deadline_mode": c.mode,
                "gap_minutes": f"{c.gap:g}",
                "successes": c.successes,
                "trials": c.trials,
                "rate": f"{c.rate:.4f}",
                "lower": f"{c.lower:.4f}",
                "upper": f"{c.upper:.4f}",
                "clears_95": "yes" if c.clears else "no",
                "range_status": c.status,
                "failed": c.failed,
                **{f"fail_{r}": c.reasons.get(r, 0) for r in REASONS},
                "failed_multi_cause": c.multi_cause,
                "required_reviews": c.required_reviews,
                "missed_reviews": c.missed_reviews,
                "review_requests": c.review_requests,
                "duplicate_worker_min_mean": f"{c.duplicate_worker_min_mean:.2f}",
                "duplicate_worker_min_total": f"{c.duplicate_worker_min_total:.1f}",
                "extra_copies": c.extra_copies,
            }
        )
    return out


def write_table(cells: Sequence[Cell], out: Path, split: str) -> dict[str, Path]:
    rows = table_rows(cells)
    paths = {k: out / f"table_b1.{k}" for k in ("csv", "md", "html")}
    with paths["csv"].open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    caption = (
        f"Table B1. {_label(split)} Two-sided exact Clopper-Pearson bounds at 95% familywise "
        f"confidence, Bonferroni family size {FAMILY_SIZE}; target {TARGET:.0%}. Failure "
        "columns count parents per condition; one failed parent may count under several."
    )
    md = [caption, "", "| " + " | ".join(TABLE_COLUMNS) + " |"]
    md.append("|" + "|".join("---" for _ in TABLE_COLUMNS) + "|")
    md += ["| " + " | ".join(str(r[c]) for c in TABLE_COLUMNS) + " |" for r in rows]
    paths["md"].write_text("\n".join(md) + "\n")
    head = "".join(f"<th>{html.escape(c)}</th>" for c in TABLE_COLUMNS)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in TABLE_COLUMNS) + "</tr>"
        for r in rows
    )
    paths["html"].write_text(
        '<table class="oal-table-b1">'
        f"<caption>{html.escape(caption)}</caption><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table>\n"
    )
    return paths


def _marker(shape: str, x: float, y: float, color: str, r: float = 4.5) -> str:
    ring = f"stroke:{SURFACE};stroke-width:2"
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" style="fill:{color};{ring}"/>'
    if shape == "square":
        s = r * 1.7
        return (
            f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" '
            f'rx="1.5" style="fill:{color};{ring}"/>'
        )
    if shape == "triangle":
        pts = (
            f"{x:.1f},{y - r * 1.2:.1f} {x + r * 1.1:.1f},{y + r:.1f} {x - r * 1.1:.1f},{y + r:.1f}"
        )
        return f'<polygon points="{pts}" style="fill:{color};{ring}"/>'
    if shape == "diamond":
        pts = f"{x:.1f},{y - r * 1.3:.1f} {x + r:.1f},{y:.1f} {x:.1f},{y + r * 1.3:.1f} {x - r:.1f},{y:.1f}"
        return f'<polygon points="{pts}" style="fill:{color};{ring}"/>'
    if shape == "cross":
        d = r
        return (
            f'<path d="M{x - d:.1f},{y - d:.1f}L{x + d:.1f},{y + d:.1f}M{x - d:.1f},{y + d:.1f}'
            f'L{x + d:.1f},{y - d:.1f}" style="fill:none;stroke:{color};stroke-width:2.5" '
            'stroke-linecap="round"/>'
        )
    return (
        f'<rect x="{x - r:.1f}" y="{y - 1.5:.1f}" width="{2 * r:.1f}" height="3" rx="1" '
        f'style="fill:{color}"/>'
    )


def _text(x: float, y: float, s: str, size: float, colour: str, extra: str = "") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" style="fill:{colour}"{extra}>'
        f"{html.escape(s)}</text>"
    )


class _Panel:
    """One small-multiple panel: categorical gap axis (tested gaps only), y in [0, 1]. Two
    panels side by side make a figure narrow enough to be drawn at full size on a desktop
    page, so no text is smaller than 12 px there."""

    W, H = 344, 246
    L, R, T, B = 58, 12, 30, 46

    def __init__(self, ox: float, oy: float, title: str, y_title: str):
        self.ox, self.oy, self.title, self.y_title = ox, oy, title, y_title

    def x(self, gap: float) -> float:
        i = GAPS.index(float(gap))
        span = self.W - self.L - self.R
        return self.ox + self.L + span * (i + 0.5) / len(GAPS)

    def y(self, v: float) -> float:
        return self.oy + self.T + (self.H - self.T - self.B) * (1 - v)

    def open(self) -> str:
        """The mark that opens the panel's elements: a page can draw each panel as its own
        picture (oal.program.report.b_panels), one per row on a phone."""
        return f"<!--panel {self.ox:g} {self.oy:g} {self.W} {self.H}-->"

    CLOSE = "<!--/panel-->"

    def frame(self, target: bool) -> list[str]:
        s = [_text(self.ox + self.L, self.oy + 18, self.title, 13, TEXT, ' font-weight="600"')]
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            y = self.y(v)
            s.append(
                f'<line x1="{self.ox + self.L}" x2="{self.ox + self.W - self.R}" y1="{y:.1f}" '
                f'y2="{y:.1f}" style="stroke:{GRID}" stroke-width="1"/>'
            )
            s.append(
                _text(self.ox + self.L - 6, y + 4, f"{v:.0%}", TICK, TEXT_2, ' text-anchor="end"')
            )
        for g in GAPS:
            s.append(
                _text(self.x(g), self.y(0) + 17, f"{g:g}", TICK, TEXT_2, ' text-anchor="middle"')
            )
        s.append(
            _text(
                self.ox + (self.L + self.W - self.R) / 2,
                self.y(0) + 35,
                "gap (minutes)",
                TICK,
                TEXT_2,
                ' text-anchor="middle"',
            )
        )
        cy = (self.y(0) + self.y(1)) / 2
        s.append(
            _text(
                0,
                0,
                self.y_title,
                TICK,
                TEXT_2,
                f' text-anchor="middle" transform="translate({self.ox + 14:.1f},{cy:.1f}) '
                'rotate(-90)"',
            )
        )
        if target:
            y = self.y(TARGET)
            s.append(
                f'<line x1="{self.ox + self.L}" x2="{self.ox + self.W - self.R}" y1="{y:.1f}" '
                f'y2="{y:.1f}" style="stroke:{TEXT}" stroke-width="1" stroke-dasharray="4 3"/>'
            )
        return s


def _wrap(text: str, width: float, size: float) -> list[str]:
    """``text`` in lines no wider than ``width`` at font ``size`` (estimated)."""
    lines: list[str] = []
    for word in text.split():
        if lines and text_width(f"{lines[-1]} {word}", size) <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines


def _header(
    width: float, title: str, notes: Sequence[str], legend: Sequence[tuple[str, str, str]]
) -> tuple[list[str], float]:
    """The title, the notes and the legend, wrapped to ``width``; returns the elements and
    the y at which the panels start."""
    body = [_text(16, 24, title, 15, TEXT, ' font-weight="700"')]
    y = 24.0
    for n in notes:
        for line in _wrap(n, width - 32, NOTE):
            y += 17
            body.append(_text(16, y, line, NOTE, TEXT_2))
    y += 26
    cx = 16.0
    for label, color, shape in legend:
        w = 22 + text_width(label, NOTE)
        if cx > 16 and cx + w > width - 16:
            cx, y = 16.0, y + 20
        # Marked, so a page can show the legend as its own line of text (oal.program.report).
        body.append("<!--legend-->" + _marker(shape, cx + 6, y - 4, color))
        body.append(_text(cx + 16, y, label, NOTE, TEXT) + "<!--/legend-->")
        cx += w + 18
    return body, y + 14


def _svg(width: float, height: float, title: str, desc: str, body: list[str]) -> str:
    """A standalone SVG in the page's colours: every colour is a CSS variable of the report
    (light and dark schemes, print) with the light palette as its fallback, so the file also
    reads on its own."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="wide" viewBox="0 0 {width:.0f} '
        f'{height:.0f}" width="{width:.0f}" height="{height:.0f}" '
        f'font-family="system-ui, sans-serif" role="img" aria-label="{html.escape(title)}">'
        f"<title>{html.escape(title)}</title>"
        + (f"<desc>{html.escape(desc)}</desc>" if desc else "")
        + f'<rect width="100%" height="100%" style="fill:{SURFACE}"/>'
        + "".join(body)
        + "</svg>\n"
    )


def figure_curves(curves: Sequence[Curve], mode: str, split: str, number: str) -> str:
    """Figure B1 (fixed) or B2 (return-aligned): workload x relay panels, one curve per
    policy with its simultaneous band, the 95% target, and a ring at the end of each
    demonstrated range."""
    width = 16 * 2 + 2 * _Panel.W
    title = f"Figure {number}. Unassisted success by gap, {MODE_LABELS[mode]}"
    notes = [
        *_label(split).split(". ", 1),
        (
            f"Bars: 95% familywise bounds (family {FAMILY_SIZE}); open ring: lower bound at "
            "the end of a demonstrated range; dashed line: the 95% target."
        ),
    ]
    body, top = _header(
        width,
        title,
        notes,
        [(POLICY_LABELS[p], SERIES[i], MARKERS[i]) for i, p in enumerate(POLICIES)]
        + [("95% target", TEXT, "bar")],
    )
    for wi, w in enumerate(WORKLOADS):
        for ri, rel in enumerate(RELAYS):
            pan = _Panel(
                16 + ri * _Panel.W,
                top + wi * _Panel.H,
                f"{w.capitalize()} workload, {rel} relay",
                "Share of parents succeeding",
            )
            body.append(pan.open())
            body += pan.frame(target=True)
            for pi, p in enumerate(POLICIES):
                cv = next(
                    (
                        c
                        for c in curves
                        if (c.policy, c.workload, c.relay, c.mode) == (p, w, rel, mode)
                    ),
                    None,
                )
                if cv is None:
                    continue
                color, shape = SERIES[pi], MARKERS[pi]
                dx = (pi - 1.5) * 5  # dodge so bands do not overlap
                pts = [(pan.x(c.gap) + dx, pan.y(c.rate)) for c in cv.cells]
                for c, (px, _) in zip(cv.cells, pts, strict=True):
                    body.append(
                        f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{pan.y(c.lower):.1f}" '
                        f'y2="{pan.y(c.upper):.1f}" style="stroke:{color}" stroke-width="2" '
                        'stroke-linecap="round" opacity="0.55"/>'
                    )
                body.append(
                    '<polyline stroke-width="2" stroke-linejoin="round" '
                    f'style="fill:none;stroke:{color}" points="'
                    + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
                    + '"/>'
                )
                for c, (px, py) in zip(cv.cells, pts, strict=True):
                    tip = (
                        f"{POLICY_LABELS[p]}, {w}/{rel}, {MODE_LABELS[mode]}, gap {c.gap:g} min: "
                        f"{c.successes}/{c.trials} = {c.rate:.1%}, simultaneous "
                        f"[{c.lower:.1%}, {c.upper:.1%}], {c.status}"
                    )
                    body.append(f"<g><title>{html.escape(tip)}</title>")
                    body.append(_marker(shape, px, py, color))
                    body.append("</g>")
                if cv.range.longest is not None:
                    end = next(c for c in cv.cells if c.gap == cv.range.longest)
                    ex = pan.x(end.gap) + dx
                    body.append(
                        f'<circle cx="{ex:.1f}" cy="{pan.y(end.lower):.1f}" r="6" '
                        f'style="fill:none;stroke:{color}" stroke-width="2"><title>'
                        f"{html.escape(POLICY_LABELS[p])}: {range_statement(cv.range)}"
                        "</title></circle>"
                    )
            body.append(_Panel.CLOSE)
    return _svg(width, top + 2 * _Panel.H + 6, title, notes[-1], body)


def figure_components(cells: Sequence[Cell], split: str, mode: str, number: str) -> str:
    """Figure B3 for one deadline mode: share of parents failing each condition, by gap, one
    panel per policy (pooled over workloads and relays). Only causes that failed at least one
    parent in this mode are drawn; the others are named in a note and in the description. A
    failed parent may count under several causes, so the shares need not sum to the failure
    rate."""
    mine = [c for c in cells if c.mode == mode]
    seen = [r for r in REASONS if any(c.reasons.get(r, 0) for c in mine)]
    never = [REASON_LABELS[r][:1].lower() + REASON_LABELS[r][1:] for r in REASONS if r not in seen]
    width = 16 * 2 + 2 * _Panel.W
    title = f"Figure {number}. Failure causes by gap, {MODE_LABELS[mode]}"
    zero = (
        "Never a cause in these runs (0 parents at every gap and policy, not drawn): "
        + ", ".join(never)
        + "."
        if never
        else ""
    )
    pooled = "Pooled over workloads and relays. A failed parent may count under several causes."
    notes = [*_label(split).split(". ", 1), pooled, *([zero] if zero else [])]
    body, top = _header(
        width,
        title,
        notes,
        [(REASON_LABELS[r], SERIES[REASONS.index(r)], MARKERS[REASONS.index(r)]) for r in seen],
    )
    for pi, p in enumerate(POLICIES):
        pan = _Panel(
            16 + (pi % 2) * _Panel.W,
            top + (pi // 2) * _Panel.H,
            POLICY_LABELS[p],
            "Share of parents failing",
        )
        body.append(pan.open())
        body += pan.frame(target=False)
        for j, reason in enumerate(seen):
            ri = REASONS.index(reason)
            pts = []
            for g in GAPS:
                cs = [c for c in mine if (c.policy, c.gap) == (p, g)]
                n = sum(c.trials for c in cs)
                if n == 0:
                    continue
                k = sum(c.reasons.get(reason, 0) for c in cs)
                pts.append((g, k, n))
            if not pts:
                continue
            xy = [(pan.x(g) + (j - (len(seen) - 1) / 2) * 4, pan.y(k / n)) for g, k, n in pts]
            body.append(
                '<polyline stroke-width="2" stroke-linejoin="round" '
                f'style="fill:none;stroke:{SERIES[ri]}" points="'
                + " ".join(f"{a:.1f},{b:.1f}" for a, b in xy)
                + '"/>'
            )
            for (g, k, n), (x, y) in zip(pts, xy, strict=True):
                tip = (
                    f"{POLICY_LABELS[p]}, {MODE_LABELS[mode]}, gap {g:g} min: "
                    f"{REASON_LABELS[reason]} {k}/{n}"
                )
                body.append(f"<g><title>{html.escape(tip)}</title>")
                body.append(_marker(MARKERS[ri], x, y, SERIES[ri], 4))
                body.append("</g>")
        body.append(_Panel.CLOSE)
    rows = (len(POLICIES) + 1) // 2
    return _svg(width, top + rows * _Panel.H + 6, title, f"{pooled} {zero}".strip(), body)


def ranges_table(curves: Sequence[Curve]) -> list[dict]:
    return [
        {
            "policy": c.policy,
            "workload": c.workload,
            "relay": c.relay,
            "deadline_mode": c.mode,
            "longest_demonstrated_gap_min": c.range.longest,
            "statement": range_statement(c.range),
            "reason": c.range.reason,
            "demonstrated": [g for g, s in c.range.status.items() if s == DEMONSTRATED],
        }
        for c in curves
    ]


class PlanningCheckFailed(AssertionError):
    """The registered planning checks disagree with the protocol (exit 3)."""


def report(rows_path: str | Path, out: str | Path, *, allow_incomplete: bool = False) -> dict:
    """Write every output to ``out`` and return the summary written to ``summary.json``."""
    rows = load_rows(rows_path)
    split = split_of(rows)
    comp = completeness(rows)
    if not comp.complete and not allow_incomplete:
        raise ValueError(
            f"{comp.describe()}. Resume the run, or pass --allow-incomplete for a partial view."
        )
    expected = DEV_PARENTS if split == "dev" else EVAL_PARENTS
    if comp.complete and set(comp.parents.values()) != {expected} and not allow_incomplete:
        raise ValueError(
            f"{split} expects {expected} parents per workload/relay, found {comp.parents}"
        )
    plan = planning_checks()
    bad = [p for p in plan if not p["matches"] or p["clears_95"] != p["published_clears"]]
    if bad:
        raise PlanningCheckFailed(f"planning checks disagree with the protocol: {bad}")
    cells, curves = analyse(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = write_table(cells, out, split)
    figs = {
        "B1": out / "figure_b1.svg",
        "B2": out / "figure_b2.svg",
        "B3": out / "figure_b3.svg",
        "B3b": out / "figure_b3_return_aligned.svg",
    }
    figs["B1"].write_text(figure_curves(curves, "fixed", split, "B1"))
    figs["B2"].write_text(figure_curves(curves, "next_return", split, "B2"))
    figs["B3"].write_text(figure_components(cells, split, "fixed", "B3a"))
    figs["B3b"].write_text(figure_components(cells, split, "next_return", "B3b"))
    (out / "not_licensed.txt").write_text(NOT_LICENSED + "\n")
    run_manifest = None
    rm = Path(str(rows_path) + ".run.json")
    if rm.exists():
        run_manifest = json.loads(rm.read_text())
    summary = {
        "protocol": PROTOCOL,
        "split": split,
        "label": _label(split),
        "evidence": "simulated",
        "rows": len(rows),
        "cells": len(cells),
        "family_size": FAMILY_SIZE,
        "familywise_confidence": CONFIDENCE,
        "target": TARGET,
        "completeness": comp.describe(),
        "complete": comp.complete,
        "planning_checks": plan,
        "ranges": ranges_table(curves),
        "capacity": (run_manifest or {}).get("capacity"),
        "placement": (run_manifest or {}).get("placement"),
        "throughput_measured": (run_manifest or {}).get("throughput_measured"),
        "not_licensed": NOT_LICENSED,
        # The rows this summary was computed from and the freeze its run is bound to.
        **analysis_binding(Path(rows_path)),
        "outputs": {
            **{f"table_b1_{k}": str(v) for k, v in tables.items()},
            **{f"figure_{k.lower()}": str(v) for k, v in figs.items()},
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rows", help="rows written by `oal gaps run`")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="analyse a partial or unpaired run (labelled incomplete)",
    )
    a = ap.parse_args(argv)
    # The program's exit convention: 2 refused (rows that are missing, malformed, incomplete
    # or of another namespace), 3 a registered check failed (the planning checks disagree
    # with the protocol); never an uncaught exception that would read as a crash.
    try:
        s = report(a.rows, a.out, allow_incomplete=a.allow_incomplete)
    except (OSError, ValueError) as e:
        print(f"b_gaps: refused: {e}", file=sys.stderr)
        return 2
    except PlanningCheckFailed as e:
        print(f"b_gaps: blocked: {e}", file=sys.stderr)
        return 3
    print(s["label"])
    print(f"{s['rows']} rows, {s['cells']} cells; {s['completeness']}")
    for p in s["planning_checks"]:
        print(
            f"planning {p['successes']}/{p['trials']} (family {p['family_size']}): "
            f"lower {p['lower']:.4%} (protocol {p['published']:.2%})"
        )
    for r in s["ranges"]:
        print(
            f"{r['policy']:18} {r['workload']:5} {r['relay']:8} {r['deadline_mode']:11} "
            f"{r['statement']}"
        )
    print(f"outputs in {a.out}")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.program import b_gaps as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
