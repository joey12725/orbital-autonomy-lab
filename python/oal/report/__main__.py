"""Command line: ``python -m oal.report --in RESULTS.jsonl --out report.html``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..stats import MIN_SCENARIOS
from .html import ReportOptions, file_digest, render_report
from .load import EVIDENCE_LABELS, ResultsError, load_results


def parse_weights(text: str) -> dict[str, float]:
    """``regime=weight,regime=weight`` -> mapping. Weights are validated later."""
    out: dict[str, float] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, sep, value = part.partition("=")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected regime=weight, got {part!r}")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"weight for {name!r} is not a number") from None
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m oal.report",
        description="Render a static HTML report from per-episode JSONL results.",
    )
    p.add_argument("--in", dest="input", required=True, help="results JSONL file")
    p.add_argument("--out", required=True, help="output HTML file")
    p.add_argument("--title", default="Orbital Autonomy Lab results")
    p.add_argument("--baseline", help="policy that paired differences are measured against")
    p.add_argument("--local-only", help="local-only control for the provisional rule")
    p.add_argument("--static", help="static-allocation control for the provisional rule")
    p.add_argument(
        "--regime-weights",
        type=parse_weights,
        help="predeclared aggregate weights, e.g. stressed=0.6,ample=0.4",
    )
    p.add_argument(
        "--rule-regimes",
        type=lambda t: [x.strip() for x in t.split(",") if x.strip()],
        help="feasible but stressed regimes the provisional rule applies to, comma-separated",
    )
    p.add_argument(
        "--success-target", type=float, help="prespecified unassisted success target in [0, 1]"
    )
    p.add_argument(
        "--evidence",
        default="simulated",
        choices=EVIDENCE_LABELS,
        help="label for rows without an 'evidence' column (default: simulated)",
    )
    p.add_argument(
        "--min-rule-scenarios",
        type=int,
        default=MIN_SCENARIOS,
        help=f"paired scenarios a provisional rule needs before it can pass (default "
        f"{MIN_SCENARIOS}); below it the rule reads 'insufficient scenarios'",
    )
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = load_results(args.input)
    except (OSError, ResultsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    opt = ReportOptions(
        title=args.title,
        baseline=args.baseline,
        local_only=args.local_only,
        static=args.static,
        regime_weights=args.regime_weights,
        rule_regimes=args.rule_regimes,
        success_target=args.success_target,
        default_evidence=args.evidence,
        n_resamples=args.resamples,
        min_rule_scenarios=args.min_rule_scenarios,
        seed=args.seed,
        input_digest=file_digest(args.input),
        source_name=Path(args.input).name,
    )
    html = render_report(res, opt)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"wrote {args.out}: {res.n} rows, {res.scenario_count() if res.n else 0} scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
