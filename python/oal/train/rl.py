"""Train a conventional RL baseline and evaluate it on a fixed seed list.

    python -m oal.train.rl --algo {ddqn,ippo,rippo} --manifest PATH --episodes N \
        --seed S --out DIR [--transitions T] [--eval-seeds 0:64] [--threads 2] \
        [--backend auto|native|mock] [--resume CKPT] [--set field=value ...]

Writes config.json, metrics.jsonl, checkpoints/latest.pt, eval.jsonl and
summary.json under DIR. On the mock backend every file carries the notice that
its numbers are not results.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields

from oal.env import AbstainPolicy, RandomValidPolicy, backend_name, env_factory
from oal.rl import TRAINERS, run_training
from oal.train.common import (
    MOCK_NOTICE,
    RunDir,
    budget_report,
    file_digest,
    git_commit,
    parse_seeds,
    set_threads,
)
from oal.train.evaluate import evaluate, paired_differences, summarize


def parse_overrides(cfg_cls, items: list[str]) -> dict:
    names = {f.name for f in fields(cfg_cls)}
    out = {}
    for item in items:
        key, _, raw = item.partition("=")
        if key not in names:
            raise SystemExit(f"unknown config field {key!r} for {cfg_cls.__name__}")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m oal.train.rl",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--algo", required=True, choices=sorted(TRAINERS))
    ap.add_argument("--manifest", default=None, help="scenario manifest (required for native)")
    ap.add_argument("--episodes", type=int, required=True, help="episode budget")
    ap.add_argument(
        "--transitions",
        type=int,
        default=None,
        help="interaction budget in transitions across all nodes",
    )
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes-per-wave", type=int, default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backend", default="auto", choices=["auto", "native", "mock"])
    ap.add_argument("--controlled", default="all", help="'all' or comma-separated roles")
    ap.add_argument("--eval-seeds", default="0:64", help="held-out evaluation seeds")
    ap.add_argument(
        "--no-baselines",
        action="store_true",
        help="skip evaluating the rule and random baselines on the same seeds",
    )
    ap.add_argument("--checkpoint-every", type=int, default=0)
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    set_threads(args.threads)
    trainer_cls = TRAINERS[args.algo]
    controlled = "all" if args.controlled == "all" else args.controlled.split(",")
    factory = env_factory(args.manifest, backend=args.backend, controlled=controlled)
    overrides = parse_overrides(trainer_cls.config_cls, args.set)
    overrides.update(
        max_episodes=args.episodes,
        max_transitions=args.transitions,
        threads=args.threads,
        checkpoint_every=args.checkpoint_every,
    )
    if args.episodes_per_wave is not None:
        overrides["episodes_per_wave"] = args.episodes_per_wave

    run = RunDir(args.out, resume=args.resume is not None)
    if args.resume:
        trainer = trainer_cls.from_checkpoint(args.resume, factory, **overrides)
    else:
        trainer = trainer_cls(factory, trainer_cls.config_cls(**overrides), args.seed)
    backend = backend_name(trainer.env)
    config = {
        "algo": args.algo,
        "seed": trainer.seed,
        "config": asdict(trainer.config),
        "backend": backend,
        "manifest": args.manifest,
        "manifest_sha256": file_digest(args.manifest),
        "schema_digest": trainer.env.schema_digest,
        "feature_names": trainer.env.feature_names,
        "controlled": controlled,
        "eval_seeds": args.eval_seeds,
        "resume": args.resume,
        "git_commit": git_commit(),
        "argv": sys.argv if argv is None else ["python", "-m", "oal.train.rl", *argv],
    }
    if backend == "mock":
        config["notice"] = MOCK_NOTICE
    run.write_json("config.json", config)

    def log(m):
        if not args.quiet:
            print(
                json.dumps({k: m[k] for k in ("wave", "episodes", "transitions", "train_share")}),
                flush=True,
            )

    metrics = run_training(trainer, run.path, log=log)
    seeds = parse_seeds(args.eval_seeds)
    per_seed = evaluate(
        trainer.policy(greedy=True),
        factory,
        seeds,
        episodes_per_batch=trainer.config.episodes_per_wave,
    )
    for row in per_seed:
        run.append_jsonl("eval.jsonl", {"policy": args.algo, **row})
    evaluation = {args.algo: summarize(per_seed)}
    if not args.no_baselines:
        for name, pol in (("rule", AbstainPolicy()), ("random", RandomValidPolicy(0))):
            rows = evaluate(
                pol, factory, seeds, episodes_per_batch=trainer.config.episodes_per_wave
            )
            for row in rows:
                run.append_jsonl("eval.jsonl", {"policy": name, **row})
            evaluation[name] = summarize(rows)
            evaluation[f"{args.algo}_minus_{name}"] = paired_differences(per_seed, rows)
    summary = {
        "algo": args.algo,
        "backend": backend,
        "waves": metrics["waves"],
        "episodes": metrics["episodes"],
        "updates": metrics["updates"],
        **budget_report(metrics["transitions"], args.transitions),
        "final_train_share": metrics["final_train_share"],
        "evaluation": evaluation,
        "checkpoint": str(run.path / "checkpoints" / "latest.pt"),
    }
    if backend == "mock":
        summary["notice"] = MOCK_NOTICE
    run.write_json("summary.json", summary)
    if not args.quiet:
        print(
            json.dumps(
                {"summary": str(run.path / "summary.json"), "evaluation": evaluation}, indent=2
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
