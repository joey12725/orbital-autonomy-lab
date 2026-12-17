"""The headline chart of docs/results.md: what each registered comparison measured.

``collect`` reads the finished run's own analysis files and writes the few headline numbers to
``docs/results/headline.json``. ``draw`` turns that file into the two committed SVG files, one
for light and one for dark pages. Nothing is computed here: every number is copied from the
analysis that registered it.

    python -m oal.program.results_figure collect --runs ../runs/program
    python -m oal.program.results_figure draw
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
HEADLINE = REPO / "docs" / "results" / "headline.json"
IMAGES = REPO / "docs" / "images"
SCHEMA = "oal.program.headline/1"
BAR = 5.0

THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "muted": "#666666",
        "grid": "#e4e4e4",
        "zero": "#9c9c9c",
        "decides": "#257de0",
        "describes": "#8a8a8a",
        "bar": "#191919",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "zero": "#6f6f6f",
        "decides": "#338ced",
        "describes": "#9c9c9c",
        "bar": "#efefef",
    },
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _row(
    exp: str, label: str, est: float, lo: float, hi: float, conf: float, n: int, decides: bool
) -> dict:
    return {
        "experiment": exp,
        "label": label,
        "estimate_points": round(est, 4),
        "lower_points": round(lo, 4),
        "upper_points": round(hi, 4),
        "confidence": round(conf, 6),
        "parents": n,
        "decides_a_registered_question": decides,
    }


def collect(runs: Path) -> dict:
    """The headline numbers of a finished evaluation run, copied from its analysis files."""
    a = _load(runs / "a/eval/analysis/summary.json")
    c = _load(runs / "c/eval/analysis.json")
    d = _load(runs / "d/eval/pilot/report/report.json")
    e = _load(runs / "e/eval/analysis.json")
    freeze = _load(runs / "freeze.json")
    if a["mode"] != "evaluation" or not a["confirmatory"] or c["study_status"] != "scored":
        raise ValueError("the headline is read from a finished evaluation run only")
    rows = []
    best = a["rstar"]
    for control, name in (("local_only", "local-only"), ("static_split", "the fixed plan")):
        pair = next(
            p for p in a["pairwise_adjusted"] if {p["policy"], p["baseline"]} == {control, best}
        )
        # the analysis stores control minus rule; the chart shows rule minus control
        sign = 1 if pair["policy"] == best else -1
        ends = sorted((sign * pair["lower_pp"], sign * pair["upper_pp"]))
        est = sign * pair["estimate_pp"]
        rows.append(
            _row(
                "A",
                f"Best live rule minus {name}",
                est,
                ends[0],
                ends[1],
                pair["confidence"],
                pair["parents"],
                True,
            )
        )
    c1 = c["contrasts"]["c1_full_minus_rule_weighted"]
    rows.append(
        _row(
            "C",
            "Learned ranker minus age-aware rule",
            c1["estimate"],
            c1["lower"],
            c1["upper"],
            c1["confidence"],
            c1["n"],
            True,
        )
    )
    evaluated = {r["n_parents"] for r in d["evaluation"]}
    if len(evaluated) != 1:
        raise ValueError("the pilot's policies were evaluated on different numbers of parents")
    for m in d["seeds"]:
        rows.append(
            _row(
                "D",
                f"{m['method'].removeprefix('Independent ')} minus frozen rule",
                m["seed_averaged_minus_rstar_pp"],
                m["seed_averaged_lo95"],
                m["seed_averaged_hi95"],
                0.95,
                next(iter(evaluated)),
                False,
            )
        )
    for key, label in (
        ("storage_125_vs_100", "Battery 125% minus 100% (exploratory)"),
        ("storage_100_vs_075", "Battery 100% minus 75% (exploratory)"),
    ):
        u = e["unconditional"][key]
        rows.append(
            _row(
                "E",
                label,
                u["estimate"],
                u["nominal"][0],
                u["nominal"][1],
                0.95,
                u["parents"],
                False,
            )
        )
    return {
        "schema": SCHEMA,
        "protocol": "OAL-CPU-01",
        "evidence": "simulated, held-out evaluation parents",
        "commit": freeze["git_revision"],
        "freeze_fingerprint": a["freeze_fingerprint"],
        "unit": "points of split share (0.01 of the share of offered value credited on time)",
        "registered_bar_points": BAR,
        "rows": rows,
    }


def _fmt(x: float) -> str:
    return f"{x:+.2f}".replace("-", "−")


def draw(head: dict, theme: str) -> str:
    """One SVG forest chart: estimate and interval per row, on one axis in points."""
    t = THEMES[theme]
    if head.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} file")
    width, left, right, top, step = 860, 310, 160, 92, 34
    lo_axis, hi_axis = -6.0, 22.0
    rows = head["rows"]
    bottom = top + step * len(rows)
    height = bottom + 102

    def x(v: float) -> float:
        return left + (v - lo_axis) / (hi_axis - lo_axis) * (width - left - right)

    font = "font-family=\"system-ui, -apple-system, 'Segoe UI', sans-serif\""
    out = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-labelledby="t d" {font}>'
        ),
        '<title id="t">Simulated differences in split share from the registered run</title>',
        '<desc id="d">'
        + escape(
            "; ".join(
                f"{r['experiment']}, {r['label']}: {_fmt(r['estimate_points'])} points, "
                f"{_fmt(r['lower_points'])} to {_fmt(r['upper_points'])}"
                for r in rows
            )
        )
        + "</desc>",
        f'<rect width="{width}" height="{height}" fill="{t["surface"]}"/>',
        (
            f'<text x="20" y="30" font-size="16" font-weight="600" fill="{t["ink"]}">'
            "Simulated differences in split share, in points</text>"
        ),
    ]
    # legend
    for lx, kind, text in (
        (20, "decides", "decides a registered question"),
        (262, "describes", "descriptive or pilot: no verdict"),
    ):
        out.append(f'<circle cx="{lx + 6}" cy="52" r="4.5" fill="{t[kind]}"/>')
        out.append(f'<text x="{lx + 18}" y="56" font-size="12.5" fill="{t["muted"]}">{text}</text>')
    # axis
    for v in (-5, 0, 5, 10, 15, 20):
        colour = t["zero"] if v == 0 else t["grid"]
        if v != BAR:
            out.append(
                f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 6}" y2="{bottom}" '
                f'stroke="{colour}" stroke-width="1"/>'
            )
        label = "0" if v == 0 else f"{v:+d}".replace("-", "−")
        out.append(
            f'<text x="{x(v):.1f}" y="{bottom + 18}" font-size="12" text-anchor="middle" '
            f'fill="{t["muted"]}">{label}</text>'
        )
    bar = head["registered_bar_points"]
    out.append(
        f'<line x1="{x(bar):.1f}" x2="{x(bar):.1f}" y1="{top - 6}" y2="{bottom}" '
        f'stroke="{t["bar"]}" stroke-width="1.5" stroke-dasharray="4 3"/>'
    )
    out.append(
        f'<text x="{x(bar):.1f}" y="{top - 12}" font-size="12" text-anchor="middle" '
        f'fill="{t["ink"]}">five-point margin (A and C)</text>'
    )
    # rows
    previous = None
    for i, r in enumerate(rows):
        y = top + step * i + step / 2
        if r["experiment"] != previous:
            if previous is not None:
                out.append(
                    f'<line x1="20" x2="{width - 20}" y1="{y - step / 2:.1f}" '
                    f'y2="{y - step / 2:.1f}" stroke="{t["grid"]}" stroke-width="1"/>'
                )
            out.append(
                f'<text x="20" y="{y + 4.5:.1f}" font-size="14" font-weight="600" '
                f'fill="{t["ink"]}">{escape(r["experiment"])}</text>'
            )
            previous = r["experiment"]
        out.append(
            f'<text x="44" y="{y + 4.5:.1f}" font-size="13" fill="{t["ink"]}">'
            f"{escape(r['label'])}</text>"
        )
        colour = t["decides"] if r["decides_a_registered_question"] else t["describes"]
        out.append(
            f'<line x1="{x(r["lower_points"]):.1f}" x2="{x(r["upper_points"]):.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2" '
            'stroke-linecap="round"/>'
        )
        # end caps, and a dot narrower than the narrowest interval, so every interval shows
        for end in ("lower_points", "upper_points"):
            out.append(
                f'<line x1="{x(r[end]):.1f}" x2="{x(r[end]):.1f}" y1="{y - 6:.1f}" '
                f'y2="{y + 6:.1f}" stroke="{colour}" stroke-width="2" stroke-linecap="round"/>'
            )
        out.append(
            f'<circle cx="{x(r["estimate_points"]):.1f}" cy="{y:.1f}" r="3.5" fill="{colour}"/>'
        )
        out.append(
            f'<text x="{width - 20}" y="{y + 4.5:.1f}" font-size="12.5" text-anchor="end" '
            f'fill="{t["ink"]}" style="font-variant-numeric: tabular-nums">'
            f"{_fmt(r['estimate_points'])} "
            f"[{_fmt(r['lower_points'])}, {_fmt(r['upper_points'])}]</text>"
        )
    for j, note in enumerate(
        (
            (
                "Held-out synthetic scenarios. Intervals: A 99.67% (adjusted for 15 comparisons), "
                "C 99%, D and E 95%."
            ),
            (
                "D: mean of three training seeds. E: exploratory, after 24 scripted cycles. "
                "Compare within a letter only: scenarios and weights differ."
            ),
            (
                "Frozen rule: the best live rule of A (edf_pull), fixed before the run. "
                "Age-aware rule: the same with a penalty for old messages."
            ),
        )
    ):
        out.append(
            f'<text x="20" y="{bottom + 46 + 18 * j}" font-size="12" fill="{t["muted"]}">'
            f"{note}</text>"
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    col = sub.add_parser("collect", help="write docs/results/headline.json from a finished run")
    col.add_argument("--runs", type=Path, required=True)
    sub.add_parser("draw", help="write the two SVG files from docs/results/headline.json")
    args = ap.parse_args(argv)
    if args.command == "collect":
        HEADLINE.parent.mkdir(parents=True, exist_ok=True)
        HEADLINE.write_text(json.dumps(collect(args.runs), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {HEADLINE.relative_to(REPO)}")
        return 0
    head = _load(HEADLINE)
    for theme in THEMES:
        path = IMAGES / f"results-{theme}.svg"
        path.write_text(draw(head, theme), encoding="utf-8")
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy, as every command line of the package does.
    from oal.program import results_figure as _module  # noqa: PLW0406

    sys.exit(_module.main())
