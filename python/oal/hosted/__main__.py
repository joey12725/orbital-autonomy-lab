"""Command line for the hosted references.

    python -m oal.hosted estimate --decisions 1000
    python -m oal.hosted run --model gpt-6-luna --records RECORDS.jsonl --out CHOICES.jsonl \
        --cache CACHE_DIR --private-dir PRIVATE_DIR --summary SUMMARY.json [--mock | --live]

``run`` reads one record JSON per line (the output of ``BatchEnv.records_json()``) and
writes one choice per line. Without ``--live`` or ``--mock`` it replays live recordings
from the cache and fails on any request that was never recorded. ``--live`` is the only
mode that contacts the API; it reads OPENAI_API_KEY from the environment and stops at the
spend cap. ``--mock`` answers with a deterministic stand-in; its responses are cached
apart from live ones and never replayed as a model's answers. ``--replicate N`` repeats
the same requests under separate cache entries to estimate hosted variability.

The choices file and the public summary are written even when the run stops early.
Exit status: 0 every decision completed; 3 spend cap reached; 4 replay found an
unrecorded request; 5 at least one decision ended in a transport failure (the engine
would apply the local fallback, so the run does not measure the model); 6 a fatal
transport error (bad key, no permission, unknown model) stopped the run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budget import SpendCapExceeded, SpendLedger
from .cache import CacheMiss, ResponseCache
from .client import TRANSPORT_FAILURE, HostedClient, HostedRunLog
from .config import DEFAULT_CONFIG, load_config
from .policy import HostedPolicy
from .transport import FatalTransportError, MockTransport, OpenAITransport


def cmd_estimate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(
        f"Planning estimate from rates dated {cfg.rates_as_of} (illustrative, not measured): "
        f"{args.input_tokens} uncached input and {args.output_tokens} output tokens per "
        f"decision, {args.decisions} decisions, no retries."
    )
    for model in sorted(cfg.models):
        per = cfg.estimate_usd(model, args.input_tokens, args.output_tokens)
        print(f"  {model:<16} ${per * args.decisions:,.2f}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    transport = None
    if args.live:
        transport = OpenAITransport(live=True)
    elif args.mock:
        transport = MockTransport()
    cap = cfg.default_spend_cap_usd if args.spend_cap is None else args.spend_cap
    ledger = SpendLedger(cap)
    log = HostedRunLog(args.private_dir)
    client = HostedClient(
        args.model,
        config=cfg,
        ledger=ledger,
        transport=transport,
        cache=ResponseCache(args.cache),
        log=log,
        effort=args.effort,
        replicate=args.replicate,
    )
    policy = HostedPolicy(client, max_workers=args.workers)
    records = [
        line.rstrip("\n")
        for line in Path(args.records).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    status = 0
    out_lines: list[str] = []

    def emit(decisions) -> None:
        for d in decisions:
            out_lines.append(
                json.dumps(
                    {
                        "request_hash": d.request_hash,
                        "replicate": d.replicate,
                        "action": int(d.action),
                        "reason": d.reason,
                        "cached": d.cached,
                    }
                )
            )

    try:
        for start in range(0, len(records), args.batch):
            chunk = records[start : start + args.batch]
            try:
                policy.act(chunk)
            finally:
                emit(policy.last_decisions)
    except SpendCapExceeded as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        status = 3
    except CacheMiss as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        status = 4
    except FatalTransportError as exc:
        print(f"stopped: fatal transport error: {exc}", file=sys.stderr)
        status = 6
    finally:
        Path(args.out).write_text("".join(line + "\n" for line in out_lines), encoding="utf-8")
        log.write_public_summary(args.summary, cfg, ledger)
        print(
            f"{len(out_lines)} of {len(records)} decisions; spent ${ledger.spent_usd:.4f} "
            f"of ${ledger.cap_usd:.2f}"
        )
    failures = sum(d.reason == TRANSPORT_FAILURE for d in log.decisions)
    if failures:
        print(
            f"{failures} decision(s) ended in a transport failure; the engine would apply "
            "the local fallback for them",
            file=sys.stderr,
        )
        if status == 0:
            status = 5
    return status


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m oal.hosted")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="rates and request settings")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("estimate", help="planning cost estimate from the rates table")
    e.add_argument("--decisions", type=int, default=1000)
    e.add_argument("--input-tokens", type=int, default=800)
    e.add_argument("--output-tokens", type=int, default=200)
    e.set_defaults(func=cmd_estimate)
    r = sub.add_parser("run", help="decide a file of records with one hosted model")
    r.add_argument("--model", required=True)
    r.add_argument("--records", required=True, help="one record JSON per line")
    r.add_argument("--out", required=True, help="choices JSONL")
    r.add_argument("--cache", required=True, help="recorded-response cache directory")
    r.add_argument("--private-dir", required=True, help="private hosted response log")
    r.add_argument("--summary", required=True, help="public summary JSON (no response text)")
    r.add_argument("--effort", choices=["low", "medium"], default=None)
    r.add_argument("--spend-cap", type=float, default=None, help="USD; default from config")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--batch", type=int, default=64)
    r.add_argument(
        "--replicate",
        type=int,
        default=0,
        help="repeat index; each value gets its own cache entries (default 0)",
    )
    mode = r.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="call the OpenAI API")
    mode.add_argument("--mock", action="store_true", help="deterministic mock transport")
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
