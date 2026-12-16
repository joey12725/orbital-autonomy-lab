"""Static HTML report: the three views of docs/presentation.md, "A result somebody can
challenge", plus the primary paired score.

The page is one self-contained file. It loads nothing from the network, uses inline SVG
written by :mod:`oal.report.svg`, follows the reader's light or dark preference and
reflows to phone width. Every figure and table carries its evidence label (measured,
simulated or illustrative), the number of independent scenarios behind it and the policy
revisions it shows. A view whose input columns are absent, or that has no usable rows
left after filtering, shows the open question and the test specification instead of a
chart.

Hosted references are recognized only by an explicit ``hosted`` value. A policy with
no ``hosted`` value on any of its rows is unclassified: it is labeled so, never judged
by the onboard provisional rule and never placed on the onboard cost chart.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import numpy as np

from ..stats import (
    MIN_SCENARIOS,
    beats_controls,
    bootstrap_means,
    by_regime,
    check_weights,
    compare_to_baseline,
    insufficient,
    longest_demonstrated_gap,
    paired_table,
    regime_weighted_difference,
    simultaneous_bands,
    success_counts,
    training_seed_summary,
    worst_tail,
)
from ..stats.paired import percentile_interval
from .load import EVIDENCE_LABELS, SCENARIO_KEY, Results, missing_mask
from .svg import MAX_SERIES, Chart, bar_chart, fmt_number, legend_swatch, nice_ticks

BURDEN_COLUMNS = (
    "interventions",
    "missed_reviews",
    "review_requests",
    "time_to_recovery_s",
    "unresolved",
)


@dataclass(frozen=True)
class ReportOptions:
    """Choices that must be declared before the report is read."""

    title: str = "Orbital Autonomy Lab results"
    baseline: str | None = None
    local_only: str | None = None
    static: str | None = None
    regime_weights: Mapping[str, float] | None = None
    rule_regimes: Sequence[str] | None = None
    success_target: float | None = None
    default_evidence: str = "simulated"
    n_resamples: int = 10_000
    seed: int = 0
    confidence: float = 0.95
    min_rule_scenarios: int = MIN_SCENARIOS
    input_digest: str = ""
    source_name: str = ""
    notes: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.default_evidence not in EVIDENCE_LABELS:
            raise ValueError(f"default_evidence must be one of {EVIDENCE_LABELS}")
        if self.success_target is not None and not 0 <= self.success_target <= 1:
            raise ValueError("success_target must lie in [0, 1]")
        if self.min_rule_scenarios < 2:
            raise ValueError("min_rule_scenarios must be at least 2")


# ----------------------------------------------------------------------------- helpers


def _str_col(res: Results, name: str) -> np.ndarray:
    arr = res[name]
    miss = missing_mask(arr)
    return np.array([None if m else str(v) for v, m in zip(arr, miss, strict=True)], dtype=object)


def _float_col(res: Results, name: str) -> np.ndarray:
    arr = res[name]
    if arr.dtype.kind in "biuf":
        return arr.astype(float)
    out = np.full(len(arr), np.nan)
    for i, v in enumerate(arr):
        if isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
            out[i] = float(v)
    return out


def _bool_col(res: Results, name: str) -> np.ndarray:
    """Booleans as 1.0 / 0.0, NaN when missing."""
    return _float_col(res, name)


def policy_is_hosted(res: Results) -> dict[str, bool | None]:
    """``True`` for a hosted reference (any row says so), ``False`` for an onboard
    policy (every row says so) and ``None`` when the kind is not recorded on every row.
    ``None`` fails closed: such a policy is neither judged nor plotted as onboard."""
    pol = _str_col(res, "policy")
    h = _bool_col(res, "hosted") if "hosted" in res else np.full(res.n, np.nan)
    out: dict[str, bool | None] = {}
    for p in sorted(set(pol)):
        v = h[pol == p]
        if np.any(v == 1):
            out[p] = True
        elif len(v) and np.all(v == 0):
            out[p] = False
        else:
            out[p] = None
    return out


def role(kind: bool | None) -> str:
    if kind is None:
        return "kind not recorded"
    return "hosted reference (hypothetical)" if kind else "onboard candidate"


UNCLASSIFIED_NOTE = (
    "No hosted value is recorded for {names}. Each row must say whether its policy is a "
    "hosted reference (hosted: true) or onboard (hosted: false), so these are not judged "
    "by the provisional rule and not plotted against onboard cost."
)


def revisions(res: Results) -> dict[str, list[str]]:
    pol = _str_col(res, "policy")
    out: dict[str, set[str]] = {p: set() for p in pol}
    if res.has("policy_revision"):
        rev = _str_col(res, "policy_revision")
        for p, r in zip(pol, rev, strict=True):
            if r is not None:
                out[p].add(r)
    return {p: sorted(v) for p, v in sorted(out.items())}


def evidence_of(res: Results, default: str) -> list[str]:
    if not res.has("evidence"):
        return [default] if res.n else []
    ev = _str_col(res, "evidence")
    labels = {default if e is None else e for e in ev}
    return [e for e in EVIDENCE_LABELS if e in labels]


def scenario_values(res: Results, policy: str, column: str) -> np.ndarray:
    """Per-scenario mean of ``column`` for one policy (repeated runs averaged)."""
    pol = _str_col(res, "policy")
    vals = _float_col(res, column)
    keys = res.scenario_keys()
    acc: dict[tuple, list[float]] = {}
    for i in np.flatnonzero(pol == policy):
        if math.isfinite(vals[i]):
            acc.setdefault(keys[i], []).append(vals[i])
    return np.array([np.mean(acc[k]) for k in sorted(acc, key=lambda k: tuple(map(str, k)))])


def _cell(v: object) -> str:
    return escape(str(v))


def _pct(v: float, digits: int = 1) -> str:
    return "–" if not math.isfinite(v) else f"{100 * v:.{digits}f}%"


def _pp(v: float) -> str:
    return f"{v:+.2f}"


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    caption: str = "",
    numeric_from: int = 1,
    *,
    meta: str,
    numeric_to: int | None = None,
) -> str:
    """A labeled table. Cells are pre-escaped HTML. Columns ``numeric_from`` up to (not
    including) ``numeric_to`` are right-aligned. ``meta`` is the evidence label block."""
    end = len(headers) if numeric_to is None else numeric_to

    def cls(i: int) -> str:
        return " class=num" if numeric_from <= i < end else ""

    head = "".join(f'<th scope="col"{cls(i)}>{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f"<td{cls(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows
    )
    cap = f"<caption>{escape(caption)}</caption>" if caption else ""
    return (
        f'<div class="labeled">{meta}<div class="table-wrap"><table>{cap}<thead><tr>{head}'
        f"</tr></thead><tbody>{body}</tbody></table></div></div>"
    )


class Palette:
    """Fixed series assignment by policy name: color follows the policy everywhere."""

    def __init__(self, policies: Sequence[str]) -> None:
        self.index = {p: i for i, p in enumerate(sorted(policies))}

    def series(self, policy: str) -> int:
        return self.index.get(policy, MAX_SERIES)

    def legend(
        self,
        policies: Sequence[str],
        revs: Mapping[str, list[str]],
        hollow: Mapping[str, bool] | None = None,
    ) -> str:
        items = []
        for p in policies:
            r = ", ".join(revs.get(p, [])) or "revision not recorded"
            items.append(
                f"<li>{legend_swatch(self.series(p), not (hollow or {}).get(p, False))}"
                f"<span>{escape(p)}</span> <span class=muted>{escape(r)}</span></li>"
            )
        return f'<ul class="legend">{"".join(items)}</ul>'


def figure_meta(
    evidence: Sequence[str], scenarios: int, revs: Mapping[str, list[str]], extra: str = ""
) -> str:
    ev = (
        " ".join(
            f'<span class="ev ev-{escape(e)}">{escape(e.capitalize())}</span>' for e in evidence
        )
        or '<span class="ev">No rows</span>'
    )
    rev_text = (
        "; ".join(
            f"{escape(p)} {escape(', '.join(r) if r else 'revision not recorded')}"
            for p, r in revs.items()
        )
        or "no policies"
    )
    more = f" · {escape(extra)}" if extra else ""
    return (
        f'<p class="figmeta">{ev} · <strong>{scenarios}</strong> independent scenario'
        f'{"s" if scenarios != 1 else ""}{more}<br><span class="muted">Policy revisions: '
        f"{rev_text}</span></p>"
    )


def open_question(question: str, specification: Sequence[str], missing: Sequence[str]) -> str:
    miss = ", ".join(f"<code>{escape(m)}</code>" for m in missing)
    spec = "".join(f"<li>{escape(s)}</li>" for s in specification)
    return (
        '<div class="open"><p class="ev ev-open">No data</p>'
        f"<p><strong>Open question.</strong> {escape(question)}</p>"
        f"<p><strong>Test specification.</strong></p><ul>{spec}</ul>"
        f'<p class="muted">The input has no rows with {miss}. Nothing is plotted.</p></div>'
    )


# ------------------------------------------------------------------ primary paired score


def _condition_groups(res: Results) -> list[tuple[str, np.ndarray]]:
    """Split rows by tested condition (gap and deadline mode) so each paired comparison
    stays within one condition."""
    cols = [c for c in ("gap_minutes", "deadline_mode") if res.has(c)]
    if not cols:
        return [("all scenarios", np.ones(res.n, dtype=bool))]
    labels = []
    for i in range(res.n):
        parts = []
        for c in cols:
            v = res[c][i]
            if c == "gap_minutes":
                parts.append(
                    "gap not recorded"
                    if v is None or (isinstance(v, float) and math.isnan(v))
                    else f"gap {fmt_number(float(v))} min"
                )
            else:
                parts.append(f"deadline {v}" if v is not None else "deadline not recorded")
        labels.append(", ".join(parts))
    labels_arr = np.array(labels, dtype=object)

    def order(lab: str) -> tuple:
        if lab.startswith("gap ") and lab.split()[1].replace(".", "", 1).isdigit():
            return (0, float(lab.split()[1]), lab)
        return (1, 0.0, lab)

    return [(lab, labels_arr == lab) for lab in sorted(set(labels), key=order)]


def primary_section(res: Results, opt: ReportOptions, pal: Palette) -> str:
    title = "Primary score: split delivery share, paired by scenario"
    question = (
        "Does a policy deliver more of the isolated cohort's value on time than the "
        "named baseline, on the same scenarios?"
    )
    spec = [
        (
            "Run every policy on the same seeded scenarios. Pair on whole scenarios "
            "(scenario family, regime and seed) and never on jobs."
        ),
        (
            "Report paired percentage-point differences from a named baseline with 95% "
            "bootstrap intervals (10,000 resamples), each regime and a predeclared "
            "regime-weighted aggregate, and the worst 5% of scenarios."
        ),
        "Pass --baseline NAME to choose the baseline before reading the results.",
    ]
    out = [f'<section id="primary"><h2>{escape(title)}</h2>']
    hosted = policy_is_hosted(res)
    pols = res.policies()
    if res.n == 0 or opt.baseline is None or opt.baseline not in pols:
        missing = ["policy = " + (opt.baseline or "<baseline>")]
        out.append(open_question(question, spec, missing))
        out.append("</section>")
        return "".join(out)
    revs = revisions(res)
    for label, mask in _condition_groups(res):
        sub = res.where(mask)
        sub_pols = sub.policies()
        if opt.baseline not in sub_pols:
            continue
        out.append(f"<h3>{escape(label)}</h3>")
        rows = []
        notes = []
        for p in sub_pols:
            if p == opt.baseline:
                continue
            cols = {c: sub[c] for c in (*SCENARIO_KEY, "policy", "split_share")}
            try:
                t = paired_table(cols, "split_share", policies=[opt.baseline, p], incomplete="drop")
            except ValueError:
                notes.append(f"{p}: no scenario shared with {opt.baseline}")
                continue
            d = compare_to_baseline(
                t,
                opt.baseline,
                n_resamples=opt.n_resamples,
                seed=opt.seed,
                confidence=opt.confidence,
            )[p]
            rows.append(
                [
                    f"{legend_swatch(pal.series(p))} {escape(p)}",
                    escape(role(hosted.get(p))),
                    str(t.n),
                    _pp(d.estimate),
                    _interval(d, opt),
                ]
            )
            if t.regimes is not None and len(set(map(str, t.regimes))) > 1:
                for r, dr in by_regime(
                    t,
                    p,
                    opt.baseline,
                    n_resamples=opt.n_resamples,
                    seed=opt.seed,
                    confidence=opt.confidence,
                ).items():
                    rows.append(
                        [
                            f"&nbsp;&nbsp;regime {escape(r)}",
                            "",
                            str(dr.n),
                            _pp(dr.estimate),
                            _interval(dr, opt),
                        ]
                    )
            if opt.regime_weights:
                present = sorted({str(r) for r in t.regimes}) if t.regimes is not None else []
                try:
                    check_weights(opt.regime_weights, present)
                    agg = regime_weighted_difference(
                        t,
                        p,
                        opt.baseline,
                        opt.regime_weights,
                        n_resamples=opt.n_resamples,
                        seed=opt.seed,
                        confidence=opt.confidence,
                    )
                    rows.append(
                        [
                            "&nbsp;&nbsp;predeclared aggregate",
                            "",
                            str(agg.n),
                            _pp(agg.estimate),
                            _interval(agg, opt),
                        ]
                    )
                except ValueError as exc:
                    notes.append(f"{p}: aggregate not computed: {exc}")
        meta = figure_meta(
            evidence_of(sub, opt.default_evidence),
            sub.scenario_count(),
            {p: revs[p] for p in sub_pols},
        )
        if rows:
            out.append(
                _table(
                    [
                        "Policy",
                        "Role",
                        "Paired scenarios",
                        f"Difference vs {opt.baseline} (pp)",
                        f"{opt.confidence:.0%} interval (pp)",
                    ],
                    rows,
                    caption=f"Split delivery share minus {opt.baseline}, percentage points.",
                    numeric_from=2,
                    meta=meta,
                )
            )
        if any("†" in r[4] for r in rows):
            notes.append(
                f"† Fewer than {opt.min_rule_scenarios} paired scenarios. The percentile "
                "bootstrap interval undercovers at this size (in simulation a nominal 95% "
                "interval covered about 85% of the time at 5 scenarios and 75% at 3); read "
                "it as descriptive, not as a result."
            )
        if not opt.regime_weights:
            notes.append(
                "No predeclared regime weights were supplied, so no aggregate is "
                "shown. Pass --regime-weights to add one."
            )
        tails = []
        for p in sub_pols:
            v = scenario_values(sub, p, "split_share")
            if len(v):
                ts = worst_tail(v, 0.05, scale=100.0)
                tails.append(
                    [
                        f"{legend_swatch(pal.series(p))} {escape(p)}",
                        str(ts.n),
                        f"{ts.percentile:.1f}",
                        f"{ts.bottom_mean:.1f}",
                        str(ts.bottom_count),
                        f"{ts.worst:.1f}",
                    ]
                )
        out.append(
            _table(
                [
                    "Policy",
                    "Scenarios",
                    "5th percentile (%)",
                    "Mean of worst 5% (%)",
                    "Scenarios in worst 5%",
                    "Worst (%)",
                ],
                tails,
                caption="Worst 5% of scenarios, split delivery share.",
                meta=meta,
            )
        )
        out.append(_rule_table(sub, opt, hosted, revs))
        out.append(_training_seed_table(sub, opt, revs, meta))
        if notes:
            out.append(
                "<ul class=notes>" + "".join(f"<li>{escape(n)}</li>" for n in notes) + "</ul>"
            )
    out.append("</section>")
    return "".join(out)


def _interval(d, opt: ReportOptions) -> str:
    """Interval cell; marked when too few scenarios back it (see the table note)."""
    cell = f"[{_pp(d.lower)}, {_pp(d.upper)}]"
    return cell + " †" if d.n < opt.min_rule_scenarios else cell


def _seed_label(s: object) -> str:
    """Seeds read from a column with gaps arrive as floats; show whole numbers plainly."""
    if isinstance(s, float) and s.is_integer():
        return str(int(s))
    return str(s)


def _training_seed_table(
    sub: Results, opt: ReportOptions, revs: Mapping[str, list[str]], meta: str
) -> str:
    """Training-seed spread, reported apart from the scenario intervals."""
    if not sub.has("training_seed"):
        return ""
    cols = {c: sub[c] for c in (*SCENARIO_KEY, "policy", "split_share", "training_seed")}
    try:
        summary = training_seed_summary(
            cols,
            "split_share",
            baseline=opt.baseline,
            n_resamples=opt.n_resamples,
            seed=opt.seed,
            confidence=opt.confidence,
        )
    except ValueError as exc:
        return f'<p class="notes">Training-seed spread not computed: {escape(str(exc))}</p>'
    rows = []
    for p, t in summary.items():
        means = ", ".join(
            f"{_seed_label(s)}: {m:.1f}"
            for s, m in zip(t.training_seeds, t.seed_means, strict=True)
        )
        diffs = ""
        if t.differences:
            diffs = ", ".join(
                f"{_seed_label(s)}: {d.estimate:+.1f} [{d.lower:+.1f}, {d.upper:+.1f}]"
                for s, d in t.differences.items()
            )
        rows.append(
            [
                escape(p),
                str(len(t.training_seeds)),
                str(t.n_scenarios),
                escape(means),
                "–" if not math.isfinite(t.sd) else f"{t.sd:.2f}",
                f"{t.minimum:.1f} – {t.maximum:.1f}",
                escape(diffs or "–"),
            ]
        )
    if not rows:
        return ""
    return _table(
        [
            "Policy",
            "Training seeds",
            "Common scenarios",
            "Mean split share by seed (%)",
            "SD across seeds (pp)",
            "Range (%)",
            f"Each seed vs {opt.baseline} (pp)",
        ],
        rows,
        caption=(
            "Training-seed variability, reported separately. The paired intervals above "
            "average each policy's training seeds within a scenario."
        ),
        numeric_from=1,
        numeric_to=3,
        meta=meta,
    )


def _rule_table(
    sub: Results, opt: ReportOptions, hosted: Mapping[str, bool], revs: Mapping[str, list[str]]
) -> str:
    if not (opt.local_only and opt.static):
        return ""
    if opt.rule_regimes:
        reg = _str_col(sub, "regime")
        sub = sub.where(np.isin(reg, list(opt.rule_regimes)))
        scope = "declared feasible but stressed regimes: " + ", ".join(opt.rule_regimes)
    else:
        scope = (
            "all regimes, because no feasible but stressed regimes were declared "
            "(pass --rule-regimes)"
        )
    pols = sub.policies()
    if opt.local_only not in pols or opt.static not in pols:
        return ""
    pol = _str_col(sub, "policy")
    hv = _float_col(sub, "hard_violations")
    viol = {p: float(np.nansum(hv[pol == p])) for p in pols}
    rows = []
    unclassified = []
    for p in pols:
        if p in (opt.local_only, opt.static):
            continue
        if hosted.get(p) is None:
            unclassified.append(p)
            continue
        if hosted.get(p):
            continue
        cols = {c: sub[c] for c in (*SCENARIO_KEY, "policy", "split_share")}
        try:
            t = paired_table(
                cols, "split_share", policies=[opt.local_only, opt.static, p], incomplete="drop"
            )
        except ValueError:
            continue
        o = beats_controls(
            t,
            p,
            local_only=opt.local_only,
            static=opt.static,
            hard_violations=viol,
            n_resamples=opt.n_resamples,
            seed=opt.seed,
            confidence=opt.confidence,
            min_scenarios=opt.min_rule_scenarios,
        )
        failed = [c.name for c in o.checks if not c.passed]
        verdict = (
            "insufficient scenarios"
            if insufficient(o)
            else "meets"
            if o.passed
            else "does not meet"
        )
        rows.append(
            [
                escape(p),
                str(t.n),
                verdict,
                escape("; ".join(failed) or "all checks pass"),
            ]
        )
    note = (
        f'<p class="notes">{escape(UNCLASSIFIED_NOTE.format(names=", ".join(unclassified)))}</p>'
        if unclassified
        else ""
    )
    if not rows:
        return note
    meta = figure_meta(
        evidence_of(sub, opt.default_evidence),
        sub.scenario_count(),
        {p: revs[p] for p in pols},
        f"scope: {scope}",
    )
    return (
        _table(
            ["Candidate", "Paired scenarios", "Provisional rule", "Failed checks"],
            rows,
            caption=(
                "Provisional rule: at least 5 points over both local-only and "
                "static placement, lower paired bound above zero, no hard "
                f"violations, judged only on at least {opt.min_rule_scenarios} paired "
                "scenarios."
            ),
            numeric_from=1,
            numeric_to=2,
            meta=meta,
        )
        + note
    )


# ------------------------------------------------------------- view 1: service vs gap


def gap_section(res: Results, opt: ReportOptions, pal: Palette) -> str:
    title = "1. Unassisted success versus contact gap"
    question = (
        "How long can the fleet keep unassisted mission success above the "
        "prespecified target as the contact gap grows?"
    )
    spec = [
        (
            "Sweep contact gaps of 0, 10, 30, 60, 120 and 240 minutes within each workload "
            "and relay regime. Untested durations stay unclassified."
        ),
        (
            "Score each scenario with the predeclared success rule: service floor, verified "
            "recovery where needed, no hard violation, no missed required review, no human "
            "action."
        ),
        "Report fixed service deadlines separately from deadlines tied to the next return.",
        (
            "Plot the success rate with simultaneous confidence bands across gaps, sample "
            "counts and failure counts by reason. Report the longest tested gap whose lower "
            "bound clears the target at that gap and every shorter tested gap."
        ),
        "Columns: gap_minutes, success, failure_reason, deadline_mode.",
    ]
    out = [f'<section id="gap"><h2>{escape(title)}</h2>']
    if not (res.has("gap_minutes") and res.has("success")):
        out.append(open_question(question, spec, ["gap_minutes", "success"]))
        out.append("</section>")
        return "".join(out)
    gap_all = _float_col(res, "gap_minutes")
    ok_all = _bool_col(res, "success")
    usable = np.isfinite(gap_all) & np.isfinite(ok_all)
    res = res.where(usable)
    if res.n == 0:
        # The columns exist but never on the same row.
        out.append(open_question(question, spec, ["gap_minutes", "success"]))
        out.append("</section>")
        return "".join(out)
    modes = _str_col(res, "deadline_mode") if res.has("deadline_mode") else np.full(res.n, None)
    families = _str_col(res, "scenario_family")
    regimes = _str_col(res, "regime")
    revs = revisions(res)
    hosted = policy_is_hosted(res)
    # One sweep per deadline mode, workload (scenario family) and regime: pooling them
    # would let an easy regime carry a hard one past the target.
    groups = sorted(
        set(zip(modes, families, regimes, strict=True)),
        key=lambda g: tuple((x is None, str(x)) for x in g),
    )
    for mode, family, regime in groups:
        sub = res.where((modes == mode) & (families == family) & (regimes == regime))
        mode_label = (
            f"Deadline mode: {mode}" if mode is not None else "Deadline mode not recorded"
        ) + f" · scenario family {family} · regime {regime}"
        out.append(f"<h3>{escape(mode_label)}</h3>")
        pols = sub.policies()
        gap = _float_col(sub, "gap_minutes")
        ok = _bool_col(sub, "success")
        pol = _str_col(sub, "policy")
        keys = sub.scenario_keys()
        key_cols = [np.array([k[j] for k in keys], dtype=object) for j in range(3)]
        tested = sorted(set(gap.tolist()))
        gmax = max(tested) if tested else 1.0
        chart = Chart(
            x_domain=(0.0, gmax if gmax > 0 else 1.0),
            y_domain=(0.0, 1.0),
            x_label="Contact gap, minutes (square-root scale)",
            y_label="Unassisted success rate",
            x_transform=math.sqrt,
            x_pad=8 + 4 * len(pols),
            margin=(14, 62, 48, 54),
        )
        chart.axes(tested, [0, 0.25, 0.5, 0.75, 1.0], y_fmt=lambda v: f"{v:.0%}")
        if opt.success_target is not None:
            chart.hline(opt.success_target, f"target {opt.success_target:.0%}")
        rows = []
        any_replicates = False
        for i, p in enumerate(pols):
            m = pol == p
            g, k, n = success_counts(gap[m], ok[m], key=[c[m] for c in key_cols])
            if np.any(k != np.round(k)):
                any_replicates = True
            b = simultaneous_bands(g, k, n, opt.confidence, family_size=len(tested))
            dx = (i - (len(pols) - 1) / 2) * 7.0
            rng_rule = (
                longest_demonstrated_gap(b.gaps, b.lower, opt.success_target)
                if opt.success_target is not None
                else None
            )
            for j in range(len(b.gaps)):
                chart.interval(b.gaps[j], b.lower[j], b.upper[j], pal.series(p), dx)
                chart.marker(
                    b.gaps[j],
                    b.rate[j],
                    pal.series(p),
                    dx=dx,
                    filled=not hosted.get(p),
                    title=(
                        f"{p}, gap {fmt_number(b.gaps[j])} min: {fmt_number(b.successes[j])}"
                        f" of {int(b.trials[j])} succeeded ({b.rate[j]:.0%}); band "
                        f"{b.lower[j]:.0%} to {b.upper[j]:.0%}"
                    ),
                )
                status = rng_rule.status[float(b.gaps[j])] if rng_rule else "no target given"
                rows.append(
                    [
                        f"{legend_swatch(pal.series(p), not hosted.get(p))} {escape(p)}",
                        fmt_number(b.gaps[j]),
                        f"{fmt_number(b.successes[j])} / {int(b.trials[j])}",
                        _pct(b.rate[j]),
                        f"{_pct(b.lower[j])} – {_pct(b.upper[j])}",
                        escape(status),
                    ]
                )
            if rng_rule is not None:
                longest = (
                    "no demonstrated range"
                    if rng_rule.longest is None
                    else f"{fmt_number(rng_rule.longest)} min"
                )
                rows.append(
                    [
                        f"&nbsp;&nbsp;<em>{escape(p)}: longest demonstrated gap</em>",
                        "",
                        "",
                        "",
                        "",
                        f"<strong>{escape(longest)}</strong>",
                    ]
                )
        extra = (
            f"bands: Bonferroni-adjusted Clopper-Pearson, {opt.confidence:.0%} "
            f"simultaneous across the {len(tested)} gaps tested here, the same divisor "
            "for every policy"
        )
        meta = figure_meta(
            evidence_of(sub, opt.default_evidence),
            sub.scenario_count(),
            {p: revs[p] for p in pols},
            extra,
        )
        svg = chart.render(
            f"Unassisted success versus contact gap, {mode_label}",
            "Success rate per tested gap and policy with simultaneous confidence bands. "
            "Untested gaps are left blank.",
        )
        out.append(
            f"<figure>{meta}{svg}"
            f"{pal.legend(pols, revs, {p: hosted.get(p, False) for p in pols})}"
            "<figcaption>Points are tested gaps only; nothing is drawn between them. "
            "Hollow markers are hosted references."
            + (
                " Repeated runs of one scenario are averaged into one trial, so some "
                "counts are fractional."
                if any_replicates
                else ""
            )
            + "</figcaption></figure>"
        )
        if opt.success_target is None:
            out.append(
                '<p class="notes">No prespecified success target was supplied, so '
                "no range is classified. Pass --success-target.</p>"
            )
        out.append(
            _table(
                [
                    "Policy",
                    "Gap (min)",
                    "Successes / scenarios",
                    "Rate",
                    "Simultaneous band",
                    "Range rule",
                ],
                rows,
                caption="Success counts and bands per tested gap.",
                meta=meta,
            )
        )
        out.append(_failure_table(sub, pols, meta))
    out.append("</section>")
    return "".join(out)


def _failure_table(sub: Results, pols: Sequence[str], meta: str) -> str:
    ok = _bool_col(sub, "success")
    pol = _str_col(sub, "policy")
    reasons = _str_col(sub, "failure_reason") if sub.has("failure_reason") else np.full(sub.n, None)
    failed = ok == 0
    labels = sorted({r if r is not None else "reason not recorded" for r in reasons[failed]})
    if not labels:
        return '<p class="notes">No failed scenarios at any tested gap.</p>'
    rows = []
    for p in pols:
        m = failed & (pol == p)
        counts = [
            int(np.sum(m & np.array([(r or "reason not recorded") == lab for r in reasons])))
            for lab in labels
        ]
        rows.append([escape(p), *map(str, counts), str(int(m.sum()))])
    return _table(
        ["Policy", *labels, "Total"],
        rows,
        caption="Failed episodes by reason, all tested gaps.",
        meta=meta,
    )


# --------------------------------------------------------- view 2: value vs onboard cost


def cost_section(res: Results, opt: ReportOptions, pal: Palette) -> str:
    title = "2. On-time value versus onboard cost"
    question = (
        "Which eligible onboard policy delivers the most on-time value for its "
        "measured energy or accelerator time, and where does extra inference stop "
        "paying for itself?"
    )
    spec = [
        (
            "Measure incremental energy or accelerator time per satellite-hour for each "
            "onboard policy under concurrent payload load, with memory and p99 latency "
            "against the declared budget."
        ),
        (
            "Compare the strongest tuned rule, the small ranker, the RL agents and each Qwen "
            "size on the same scenarios. Mark policies that exceed a limit."
        ),
        "Show hosted models only as a separate hypothetical reference with energy unavailable.",
        (
            "Columns: energy_j_per_sat_hour or accelerator_s_per_sat_hour, memory_mb, "
            "p99_latency_ms, eligible, hosted."
        ),
    ]
    out = [f'<section id="cost"><h2>{escape(title)}</h2>']
    if res.n == 0:
        out.append(open_question(question, spec, ["on_time_share"]))
        out.append("</section>")
        return "".join(out)
    hosted = policy_is_hosted(res)
    revs = revisions(res)
    pol = _str_col(res, "policy")
    pols = res.policies()
    x_col = next(
        (
            c
            for c in ("energy_j_per_sat_hour", "accelerator_s_per_sat_hour")
            if res.has(c)
            and any(
                np.any(np.isfinite(_float_col(res, c)[pol == p]))
                for p in pols
                if hosted[p] is False
            )
        ),
        None,
    )
    stats = {}
    for p in pols:
        v = scenario_values(res, p, "on_time_share")
        boot = bootstrap_means(v, opt.n_resamples, opt.seed) if len(v) else None
        lo, hi = percentile_interval(boot, opt.confidence) if boot is not None else (np.nan,) * 2
        m = pol == p
        elig = None
        if res.has("eligible"):
            e = _bool_col(res, "eligible")[m]
            e = e[np.isfinite(e)]
            elig = None if len(e) == 0 else bool(np.all(e == 1))

        def mean_of(c: str, m: np.ndarray = m) -> float:
            if not res.has(c):
                return math.nan
            x = _float_col(res, c)[m]
            x = x[np.isfinite(x)]
            return float(x.mean()) if len(x) else math.nan

        dec = float(np.nansum(_float_col(res, "decisions")[m]))
        fb = float(np.nansum(_float_col(res, "fallbacks")[m]))
        stats[p] = {
            "value": float(v.mean()) if len(v) else math.nan,
            "lo": float(lo),
            "hi": float(hi),
            "n": len(v),
            "eligible": elig,
            "x": mean_of(x_col) if x_col else math.nan,
            "energy": mean_of("energy_j_per_sat_hour"),
            "accel": mean_of("accelerator_s_per_sat_hour"),
            "memory": mean_of("memory_mb"),
            "p99": mean_of("p99_latency_ms"),
            "fallback": (fb / dec) if dec > 0 else math.nan,
            "violations": float(np.nansum(_float_col(res, "hard_violations")[m])),
        }
    onboard = [p for p in pols if hosted[p] is False]
    hosted_pols = [p for p in pols if hosted[p]]
    unclassified = [p for p in pols if hosted[p] is None]
    plotted = [p for p in onboard if math.isfinite(stats[p]["x"])]
    onboard_res = res.where(np.array([hosted[p] is False for p in pol], dtype=bool))
    if x_col is None or not plotted:
        out.append(
            open_question(question, spec, ["energy_j_per_sat_hour", "accelerator_s_per_sat_hour"])
        )
    else:
        xs = [stats[p]["x"] for p in plotted]
        ys = [stats[p][k] for p in plotted for k in ("lo", "hi")]
        x_ticks = nice_ticks(0.0, max(xs) * 1.1 if max(xs) > 0 else 1.0, 4)
        y_ticks = nice_ticks(max(0.0, min(ys) - 0.05), min(1.0, max(ys) + 0.05), 4)
        x_name = (
            "Policy energy, J per satellite-hour"
            if x_col == "energy_j_per_sat_hour"
            else "Policy accelerator time, s per satellite-hour"
        )
        chart = Chart(
            x_domain=(x_ticks[0], x_ticks[-1]),
            y_domain=(y_ticks[0], y_ticks[-1]),
            x_label=x_name,
            y_label="On-time value delivered",
            margin=(14, 70, 48, 54),
            x_pad=10,
        )
        chart.axes(x_ticks, y_ticks, y_fmt=lambda v: f"{v:.0%}")
        for p in plotted:
            s = stats[p]
            chart.interval(s["x"], s["lo"], s["hi"], pal.series(p))
            over = s["eligible"] is False
            chart.marker(
                s["x"],
                s["value"],
                pal.series(p),
                filled=not over,
                label=p + (" (over budget)" if over else ""),
                title=(
                    f"{p}: {s['value']:.1%} on time [{s['lo']:.1%}, {s['hi']:.1%}], "
                    f"{fmt_number(s['x'])} per satellite-hour, "
                    + (
                        "over budget"
                        if over
                        else "eligible"
                        if s["eligible"]
                        else "eligibility not assessed"
                    )
                ),
            )
        shown = onboard_res.where(np.isin(_str_col(onboard_res, "policy"), plotted))
        meta = figure_meta(
            evidence_of(shown, opt.default_evidence),
            shown.scenario_count(),
            {p: revs[p] for p in plotted},
            f"value intervals: {opt.confidence:.0%} bootstrap over scenarios",
        )
        svg = chart.render(
            "On-time value versus onboard cost",
            "Mean on-time value share per onboard policy against its measured cost, with "
            "eligibility marks.",
        )
        hollow = {p: stats[p]["eligible"] is False for p in plotted}
        out.append(
            f"<figure>{meta}{svg}{pal.legend(plotted, revs, hollow)}"
            "<figcaption>Hollow markers exceed a declared onboard limit and are "
            "ineligible for this budget; they keep their decision-quality result. "
            "Hosted references are not on this chart.</figcaption></figure>"
        )
        missing_cost = [p for p in onboard if p not in plotted]
        if missing_cost:
            out.append(
                '<p class="notes">No measured cost for: '
                + escape(", ".join(missing_cost))
                + ". Not plotted.</p>"
            )
    if unclassified:
        out.append(
            f'<p class="notes">{escape(UNCLASSIFIED_NOTE.format(names=", ".join(unclassified)))}'
            "</p>"
        )
    if hosted_pols:
        out.append(_hosted_strip(res, hosted_pols, stats, opt, pal, revs))
    rows = []
    for p in pols:
        s = stats[p]
        onb = hosted[p] is False
        elig = (
            "hosted reference"
            if hosted[p]
            else "kind not recorded"
            if hosted[p] is None
            else "not assessed"
            if s["eligible"] is None
            else "eligible"
            if s["eligible"]
            else "over budget"
        )
        energy = (
            "unavailable (hosted)"
            if hosted[p]
            else "not shown (kind not recorded)"
            if hosted[p] is None
            else (fmt_number(s["energy"]) if math.isfinite(s["energy"]) else "–")
        )
        rows.append(
            [
                (f"{legend_swatch(pal.series(p), onb and s['eligible'] is not False)} {escape(p)}"),
                escape(", ".join(revs[p]) or "not recorded"),
                str(s["n"]),
                f"{_pct(s['value'])} [{_pct(s['lo'])}, {_pct(s['hi'])}]",
                escape(energy),
                fmt_number(s["accel"]) if math.isfinite(s["accel"]) and onb else "–",
                fmt_number(s["memory"]) if math.isfinite(s["memory"]) and onb else "–",
                fmt_number(s["p99"]) if math.isfinite(s["p99"]) else "–",
                _pct(s["fallback"]),
                fmt_number(s["violations"]),
                escape(elig),
            ]
        )
    meta = figure_meta(evidence_of(res, opt.default_evidence), res.scenario_count(), revs)
    out.append(
        _table(
            [
                "Policy",
                "Revision",
                "Scenarios",
                "On-time value [95% CI]",
                "Energy J/sat-h",
                "Accel. s/sat-h",
                "Memory MB",
                "p99 ms",
                "Fallback rate",
                "Hard violations",
                "Budget",
            ],
            rows,
            caption="Value and cost per policy. Hosted latency is API wall-clock "
            "time and says nothing about onboard power.",
            numeric_from=2,
            numeric_to=10,
            meta=meta,
        )
    )
    out.append("</section>")
    return "".join(out)


def _hosted_strip(
    res: Results,
    hosted_pols: Sequence[str],
    stats: Mapping[str, dict],
    opt: ReportOptions,
    pal: Palette,
    revs: Mapping[str, list[str]],
) -> str:
    n = len(hosted_pols)
    ys = [stats[p][k] for p in hosted_pols for k in ("lo", "hi") if math.isfinite(stats[p][k])]
    if not ys:
        return ""
    y_ticks = nice_ticks(max(0.0, min(ys) - 0.05), min(1.0, max(ys) + 0.05), 4)
    chart = Chart(
        x_domain=(-0.5, n - 0.5),
        y_domain=(y_ticks[0], y_ticks[-1]),
        x_label="Hosted model (energy unavailable)",
        y_label="On-time value delivered",
        height=240,
    )
    chart.axes([], y_ticks, y_fmt=lambda v: f"{v:.0%}")
    for i, p in enumerate(hosted_pols):
        s = stats[p]
        chart.text(chart.sx(i), chart.height - 30, p, anchor="middle", cls="cat")
        chart.interval(i, s["lo"], s["hi"], pal.series(p))
        chart.marker(
            i,
            s["value"],
            pal.series(p),
            filled=False,
            title=f"{p}: {s['value']:.1%} on time [{s['lo']:.1%}, {s['hi']:.1%}]",
        )
    sub = res.where(np.isin(_str_col(res, "policy"), list(hosted_pols)))
    meta = figure_meta(
        evidence_of(sub, opt.default_evidence),
        sub.scenario_count(),
        {p: revs[p] for p in hosted_pols},
        "hypothetical reference, not an onboard measurement",
    )
    svg = chart.render(
        "Hosted reference models, on-time value",
        "Decision quality of hosted models on the same local records. No energy axis: "
        "hosted power is unknown.",
    )
    return (
        f"<h3>Hosted references</h3><figure>{meta}{svg}"
        "<figcaption>Hypothetical decision-quality reference. Hosted weights do not run on a "
        "satellite here, so no onboard energy, memory or eligibility is implied. Hosted runs "
        "may cover a stratified subset of scenarios.</figcaption></figure>"
    )


# --------------------------------------------------------- view 3: operational burden


def burden_section(res: Results, opt: ReportOptions, pal: Palette) -> str:
    title = "3. Operational burden"
    question = (
        "How much human supervision does each policy need, how fast does it verify "
        "recovery, and what does it leave unresolved?"
    )
    spec = [
        (
            "Count interventions and missed mandatory reviews per 1,000 satellite-hours, "
            "time from fault to verified recovery with censored nonrecoveries counted, and "
            "unresolved incidents at the horizon."
        ),
        (
            "Split by fault type and traffic intensity. A controller that never asks for help "
            "can still fail."
        ),
        (
            "Columns: satellite_hours, interventions, missed_reviews, review_requests, "
            "time_to_recovery_s, unresolved, fault_type, traffic."
        ),
    ]
    out = [f'<section id="burden"><h2>{escape(title)}</h2>']
    have = [c for c in BURDEN_COLUMNS if res.has(c)]
    if not (res.has("satellite_hours") and have):
        out.append(open_question(question, spec, ["satellite_hours", *BURDEN_COLUMNS]))
        out.append("</section>")
        return "".join(out)
    hours = _float_col(res, "satellite_hours")
    res = res.where(np.isfinite(hours) & (hours > 0))
    have = [c for c in BURDEN_COLUMNS if res.has(c)]
    if res.n == 0 or not have:
        # Columns exist, but no row has positive satellite-hours and a burden value.
        out.append(open_question(question, spec, ["satellite_hours > 0", *BURDEN_COLUMNS]))
        out.append("</section>")
        return "".join(out)
    hours = _float_col(res, "satellite_hours")
    pol = _str_col(res, "policy")
    pols = res.policies()
    revs = revisions(res)
    hosted = policy_is_hosted(res)

    def per_k(col: str, m: np.ndarray) -> float:
        if not res.has(col):
            return math.nan
        x = _float_col(res, col)[m]
        h = hours[m]
        ok = np.isfinite(x)
        return 1000.0 * float(x[ok].sum()) / float(h[ok].sum()) if ok.any() else math.nan

    rates = [per_k("interventions", pol == p) for p in pols]
    missed = [per_k("missed_reviews", pol == p) for p in pols]
    names = [
        p
        + (
            " (hosted reference)"
            if hosted[p]
            else " (kind not recorded)"
            if hosted[p] is None
            else ""
        )
        for p in pols
    ]
    meta = figure_meta(
        evidence_of(res, opt.default_evidence),
        res.scenario_count(),
        revs,
        f"{fmt_number(float(hours.sum()))} satellite-hours",
    )
    if res.has("interventions"):
        out.append(
            "<figure>"
            + meta
            + bar_chart(
                names,
                rates,
                [pal.series(p) for p in pols],
                x_label="Interventions per 1,000 satellite-hours",
                title="Interventions per 1,000 satellite-hours by policy",
                description="Human interventions normalized by satellite-hours, all fault types.",
            )
            + "</figure>"
        )
    if res.has("missed_reviews"):
        out.append(
            "<figure>"
            + meta
            + bar_chart(
                names,
                missed,
                [pal.series(p) for p in pols],
                x_label="Missed mandatory reviews per 1,000 satellite-hours",
                title="Missed mandatory reviews per 1,000 satellite-hours by policy",
                description="Missed mandatory reviews normalized by satellite-hours.",
            )
            + "<figcaption>Few interventions with many missed reviews means the controller "
            "failed to ask for help when it was required.</figcaption></figure>"
        )
    fault = _str_col(res, "fault_type") if res.has("fault_type") else np.full(res.n, None)
    traffic = _str_col(res, "traffic") if res.has("traffic") else np.full(res.n, None)
    rows = []
    for f in sorted(set(fault), key=lambda x: (x is None, str(x))):
        for tr in sorted(set(traffic), key=lambda x: (x is None, str(x))):
            for p in pols:
                m = (fault == f) & (traffic == tr) & (pol == p)
                if not m.any():
                    continue
                rec = "–"
                if res.has("time_to_recovery_s"):
                    t = _float_col(res, "time_to_recovery_s")[m]
                    done = t[np.isfinite(t)]
                    cens = int(np.sum(~np.isfinite(t)))
                    rec = (
                        f"{np.median(done) / 60:.1f}" if len(done) else "none"
                    ) + f" ({cens} censored)"
                unres = (
                    fmt_number(float(np.nansum(_float_col(res, "unresolved")[m])))
                    if res.has("unresolved")
                    else "–"
                )
                rows.append(
                    [
                        escape(f if f is not None else "not recorded"),
                        escape(tr if tr is not None else "not recorded"),
                        escape(p),
                        fmt_number(float(hours[m].sum())),
                        _fmt_rate(per_k("interventions", m)),
                        _fmt_rate(per_k("missed_reviews", m)),
                        _fmt_rate(per_k("review_requests", m)),
                        rec,
                        unres,
                    ]
                )
    out.append(
        _table(
            [
                "Fault type",
                "Traffic",
                "Policy",
                "Satellite-hours",
                "Interventions /1k sat-h",
                "Missed reviews /1k sat-h",
                "Review requests /1k sat-h",
                "Median minutes to verified recovery",
                "Unresolved",
            ],
            rows,
            caption="Operational burden by fault type and traffic intensity. "
            "Censored episodes never verified recovery before the horizon.",
            numeric_from=3,
            meta=meta,
        )
    )
    out.append("</section>")
    return "".join(out)


def _fmt_rate(v: float) -> str:
    return "–" if not math.isfinite(v) else f"{v:.2f}"


# ------------------------------------------------------------------- generic columns


def extra_section(res: Results, opt: ReportOptions) -> str:
    extras = res.extra_columns
    if not extras or res.n == 0:
        return ""
    pol = _str_col(res, "policy")
    pols = res.policies()
    numeric = [c for c in extras if res[c].dtype.kind in "biuf"]
    other = [c for c in extras if c not in numeric]
    parts = ['<section id="extra"><h2>Other recorded columns</h2>']
    meta = figure_meta(evidence_of(res, opt.default_evidence), res.scenario_count(), revisions(res))
    if numeric:
        rows = []
        for p in pols:
            m = pol == p
            cells = []
            for c in numeric:
                x = res[c][m].astype(float)
                x = x[np.isfinite(x)]
                cells.append(fmt_number(float(x.mean())) if len(x) else "–")
            rows.append([escape(p), *cells])
        parts.append(
            _table(
                ["Policy", *numeric],
                rows,
                caption="Mean per episode of columns this report does not "
                "interpret. Units are those of the producer.",
                meta=meta,
            )
        )
    if other:
        parts.append(
            "<p class=notes>Non-numeric columns kept but not summarized: "
            + escape(", ".join(other))
            + ".</p>"
        )
    parts.append("</section>")
    return "".join(parts)


# ------------------------------------------------------------------------------ page

CSS = (
    """
:root{color-scheme:light;--surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--neutral:#8a8a8a;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--measured:#006c10;--simulated:#1757ac;--illustrative:#8a5a00}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface:#191919;--page:#0b0b0b;
--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--neutral:#7a7a7a;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;
--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--measured:#53c556;--simulated:#84b9f3;
--illustrative:#f2c46d}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:920px;margin:0 auto;padding:16px}
section,header{background:var(--surface);border:1px solid var(--border);border-radius:8px;
padding:16px;margin:0 0 16px}
h1{font-size:1.4rem;margin:0 0 8px}h2{font-size:1.15rem;margin:0 0 8px}
h3{font-size:1rem;margin:16px 0 6px}
.muted{color:var(--ink2)}.notes{color:var(--ink2);font-size:.9rem}
.figmeta{font-size:.88rem;margin:6px 0}
.ev{display:inline-block;font-weight:600;font-size:.78rem;letter-spacing:.04em;
text-transform:uppercase;border:1px solid currentColor;border-radius:4px;padding:0 6px}
.ev-measured{color:var(--measured)}.ev-simulated{color:var(--simulated)}
.ev-illustrative{color:var(--illustrative)}.ev-open{color:var(--ink2)}
figure{margin:8px 0}figcaption{color:var(--ink2);font-size:.88rem}
svg.chart{width:100%;height:auto;display:block;max-width:640px}
svg.chart text{fill:var(--ink2);font-size:14px;font-family:inherit}
svg.chart text.direct,svg.chart text.value,svg.chart text.cat{fill:var(--ink);font-size:13px}
.grid line{stroke:var(--grid);stroke-width:1}.axis line{stroke:var(--axis);stroke-width:1}
.ref line{stroke:var(--ink2);stroke-dasharray:5 4;stroke-width:1.5}
.band rect{fill:var(--ink2);fill-opacity:.14}
.ci line{stroke-width:2;fill:none}
.mark .hit{fill:transparent;stroke:none}
.mark circle:not(.hit),.mark rect,.mark polygon{stroke-width:2;stroke:var(--surface)}
.mark.hollow circle:not(.hit),.mark.hollow rect,.mark.hollow polygon{fill:var(--surface)}
.mark:focus{outline:none}.mark:focus circle.hit,.mark:hover circle.hit{stroke:var(--ink2);stroke-width:1}
"""
    + "".join(
        f".s{i}.ci line{{stroke:var(--s{i})}}.mark.s{i} circle:not(.hit),.mark.s{i} rect,"
        f".mark.s{i} polygon{{fill:var(--s{i})}}.mark.s{i}.hollow circle:not(.hit),"
        f".mark.s{i}.hollow rect,.mark.s{i}.hollow polygon{{fill:var(--surface);stroke:var(--s{i})}}"
        f".bar.s{i} rect{{fill:var(--s{i})}}"
        for i in range(1, MAX_SERIES + 1)
    )
    + f"""
.s{MAX_SERIES + 1}.ci line{{stroke:var(--neutral)}}.mark.s{MAX_SERIES + 1} polygon,
.mark.s{MAX_SERIES + 1} circle:not(.hit),.mark.s{MAX_SERIES + 1} rect{{fill:var(--neutral)}}
.bar.s{MAX_SERIES + 1} rect{{fill:var(--neutral)}}
.legend{{list-style:none;padding:0;margin:6px 0;display:flex;flex-wrap:wrap;gap:4px 16px;font-size:.88rem}}
.legend li{{display:flex;align-items:center;gap:6px}}.swatch{{vertical-align:middle}}
.table-wrap{{overflow-x:auto;margin:4px 0 12px}}
td:first-child{{white-space:nowrap}}
table{{border-collapse:collapse;font-size:.86rem;width:100%}}
caption{{text-align:left;color:var(--ink2);padding:0 0 4px}}
th,td{{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.open{{border:1px dashed var(--axis);border-radius:6px;padding:8px 12px}}
code{{font-size:.85em}}
dl{{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:0;font-size:.9rem}}
dt{{color:var(--ink2)}}dd{{margin:0;overflow-wrap:anywhere}}
@media (max-width:480px){{main{{padding:8px}}section,header{{padding:12px}}}}
"""
)


def render_report(res: Results, opt: ReportOptions | None = None) -> str:
    """Render the full report as one HTML document string. Output is deterministic for a
    given input and options."""
    opt = opt or ReportOptions()
    pal = Palette(res.policies())
    revs = revisions(res)
    hosted = policy_is_hosted(res)
    pol_list = "".join(
        f"<li>{legend_swatch(pal.series(p), not hosted[p])}<span>{escape(p)}</span> "
        f"<span class=muted>{escape(', '.join(r) or 'revision not recorded')}"
        f"{' · hosted reference' if hosted[p] else ' · kind not recorded' if hosted[p] is None else ''}"
        "</span></li>"
        for p, r in revs.items()
    )
    unclassified = [p for p, k in hosted.items() if k is None]
    meta = [
        ("Source", opt.source_name or res.source or "not recorded"),
        ("Input SHA-256", opt.input_digest or "not computed"),
        ("Episode rows", str(res.n)),
        ("Independent scenarios", str(res.scenario_count() if res.n else 0)),
        ("Evidence", ", ".join(evidence_of(res, opt.default_evidence)) or "no rows"),
        ("Baseline", opt.baseline or "not declared"),
        (
            "Success target",
            "not declared" if opt.success_target is None else f"{opt.success_target:.0%}",
        ),
        (
            "Regime weights",
            "not declared"
            if not opt.regime_weights
            else ", ".join(f"{k} {v:g}" for k, v in sorted(opt.regime_weights.items())),
        ),
        (
            "Bootstrap",
            (
                f"{opt.n_resamples:,} resamples of whole scenarios, seed {opt.seed}, "
                "percentile intervals"
            ),
        ),
    ]
    header = (
        f"<header><h1>{escape(opt.title)}</h1>"
        "<p class=muted>Every figure states whether its numbers are measured, simulated or "
        "illustrative, how many independent scenarios support it and which policy "
        "revisions it shows. Uncertainty is resampled over whole scenarios, never jobs.</p>"
        "<dl>"
        + "".join(f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>" for k, v in meta)
        + "</dl>"
        + (f'<ul class="legend">{pol_list}</ul>' if pol_list else "")
        + "".join(f"<p class=notes>{escape(n)}</p>" for n in opt.notes)
        + (
            f"<p class=notes>{escape(UNCLASSIFIED_NOTE.format(names=', '.join(unclassified)))}</p>"
            if unclassified
            else ""
        )
        + "</header>"
    )
    body = (
        header
        + primary_section(res, opt, pal)
        + gap_section(res, opt, pal)
        + cost_section(res, opt, pal)
        + burden_section(res, opt, pal)
        + extra_section(res, opt)
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(opt.title)}</title><style>{CSS}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )


def file_digest(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


__all__ = ["ReportOptions", "file_digest", "render_report"]
