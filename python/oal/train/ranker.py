"""Generate forked demonstrations, train the numerical ranker, check calibration
and evaluate it against the rule on a fixed seed list.

    python -m oal.train.ranker --manifest PATH --demo-episodes 100000:100200 --seed S --out DIR \
        [--k 4] [--sample-prob 0.25] [--behaviour rule|random] [--val-fraction 0.2] \
        [--dataset demos.npz] [--epochs 60] [--std-max 0.05] [--margin-min 0.0] \
        [--trouble-max 1.0] [--eval-seeds 0:64] [--threads 2] [--backend auto|native|mock]

Seeds: --demo-episodes are demonstration indices, mapped by `oal.env.demo_seeds`
to episode seeds in the training namespace (top bit set), like RL training
seeds. The default starts past the registered demonstration stream (indices
0-99,999, experiments/program/seeds.toml), so no run touches a registered
demonstration parent. --eval-seeds are literal held-out seeds; the default 0:64 is the set the
RL CLI evaluates on, so the families pair seed by seed. A run refuses to start
when a demonstration seed, generated or loaded with --dataset, is an evaluation
seed.

Writes config.json, demos.npz (unless --dataset is given), metrics.jsonl (per
member and epoch), calibration.json, checkpoints/ranker.pt, eval.jsonl and
summary.json under DIR. Every JSONL row carries the backend (and the notice on
the mock). Demonstration and fork transitions are reported as labeling cost,
separately from evaluation. Calibration Brier scores are over the individual
continuation outcomes; the error against the averaged targets is reported as
`brier_vs_soft_target`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import numpy as np

from oal.env import AbstainPolicy, backend_label, backend_name, demo_seeds, env_factory
from oal.ranker import (
    DemoConfig,
    DemoDataset,
    RankerConfig,
    RankerPolicy,
    calibration_report,
    generate_demonstrations,
    predict_dataset,
    ranking_quality,
    save_ranker,
    train_ranker,
)
from oal.train.common import (
    DEFAULT_EVAL_SEEDS,
    MOCK_NOTICE,
    RunDir,
    file_digest,
    git_commit,
    parse_seeds,
    set_threads,
)
from oal.train.evaluate import evaluate, paired_differences, summarize


def split_by_seed(ds: DemoDataset, val_fraction: float) -> tuple[DemoDataset, DemoDataset]:
    """Hold out whole episode seeds (the last fraction in sorted order) for validation."""
    seeds = np.unique(ds.seed)
    n_val = round(len(seeds) * val_fraction)
    val_seeds = set(seeds[len(seeds) - n_val :].tolist()) if n_val else set()
    is_val = np.array([int(s) in val_seeds for s in ds.seed], bool)
    return ds.subset(~is_val), ds.subset(is_val)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m oal.train.ranker",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--manifest", default=None)
    ap.add_argument(
        "--demo-episodes",
        default="100000:100200",
        help="demonstration indices; seeds come from oal.env.demo_seeds (training namespace)",
    )
    ap.add_argument("--dataset", default=None, help="reuse an existing demos.npz")
    ap.add_argument("--k", type=int, default=4, help="matched continuations per candidate")
    ap.add_argument("--sample-prob", type=float, default=0.25)
    ap.add_argument("--behaviour", default="rule", choices=["rule", "random"])
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--std-max", type=float, default=0.05)
    ap.add_argument("--margin-min", type=float, default=0.0)
    ap.add_argument("--trouble-max", type=float, default=1.0)
    ap.add_argument(
        "--eval-seeds",
        default=DEFAULT_EVAL_SEEDS,
        help="held-out evaluation seeds, shared by all families",
    )
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--backend", default="auto", choices=["auto", "native", "mock"])
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    set_threads(args.threads)
    factory = env_factory(args.manifest, backend=args.backend)
    probe = factory(1)
    backend = backend_name(probe)
    demo_cfg = DemoConfig(
        k_continuations=args.k,
        sample_prob=args.sample_prob,
        seed=args.seed,
        behaviour=args.behaviour,
    )
    rcfg = RankerConfig(
        epochs=args.epochs,
        members=args.members,
        threads=args.threads,
        std_max=args.std_max,
        margin_min=args.margin_min,
        trouble_max=args.trouble_max,
    )
    eval_seeds = parse_seeds(args.eval_seeds)
    if args.dataset:
        ds = DemoDataset.load(args.dataset)
        episode_seeds = [int(x) for x in np.unique(ds.seed)]
    else:
        ds = None
        episode_seeds = [int(x) for x in demo_seeds(parse_seeds(args.demo_episodes))]
    overlap = set(episode_seeds) & set(eval_seeds)
    if overlap:
        raise SystemExit(f"evaluation seeds overlap demonstration seeds: {sorted(overlap)[:5]}")
    run = RunDir(args.out, label=backend_label(probe))
    config = {
        "seed": args.seed,
        "backend": backend,
        "manifest": args.manifest,
        "manifest_sha256": file_digest(args.manifest),
        "schema_digest": probe.schema_digest,
        "demo": asdict(demo_cfg),
        "demo_episodes": None if args.dataset else args.demo_episodes,
        "dataset": args.dataset,
        "ranker": asdict(rcfg),
        "val_fraction": args.val_fraction,
        "eval_seeds": args.eval_seeds,
        "git_commit": git_commit(),
        "argv": sys.argv if argv is None else ["python", "-m", "oal.train.ranker", *argv],
    }
    if backend == "mock":
        config["notice"] = MOCK_NOTICE
    run.write_json("config.json", config)

    if ds is None:
        ds = generate_demonstrations(factory, episode_seeds, demo_cfg)
        ds.save(run.path / "demos.npz")
    k = int(ds.meta.get("config", {}).get("k_continuations", demo_cfg.k_continuations))
    train_ds, val_ds = split_by_seed(ds, args.val_fraction)

    def log(rec):
        run.append_jsonl("metrics.jsonl", rec)

    ens, _ = train_ranker(train_ds, rcfg, args.seed, log=log)
    save_ranker(
        run.path / "checkpoints" / "ranker.pt",
        ens,
        rcfg,
        meta={"backend": backend, "schema_digest": probe.schema_digest},
    )

    calib = {}
    if len(val_ds):
        pred = predict_dataset(ens, val_ds)
        m = val_ds.forked
        calib = {
            "ontime": calibration_report(
                pred["ontime"].mean(0)[m], val_ds.ontime[m], targets="fraction", continuations=k
            ),
            "trouble": calibration_report(
                pred["trouble"].mean(0)[m], val_ds.trouble[m], targets="fraction", continuations=k
            ),
            "share_mse": float(np.mean((pred["share"].mean(0)[m] - val_ds.share[m]) ** 2)),
            "ranking": ranking_quality(ens, val_ds),
        }
        if backend == "mock":
            calib["notice"] = MOCK_NOTICE
        run.write_json("calibration.json", calib)

    policy = RankerPolicy(
        ens, std_max=rcfg.std_max, margin_min=rcfg.margin_min, trouble_max=rcfg.trouble_max
    )
    per_seed = evaluate(policy, factory, eval_seeds)
    rule = evaluate(AbstainPolicy(), factory, eval_seeds)
    for name, rows in (("ranker", per_seed), ("rule", rule)):
        for row in rows:
            run.append_jsonl("eval.jsonl", {"policy": name, **row})
    summary = {
        "backend": backend,
        "decisions_sampled": len(ds),
        "train_decisions": len(train_ds),
        "validation_decisions": len(val_ds),
        "labeling": {
            k: ds.meta.get(k) for k in ("behaviour_transitions", "fork_transitions", "k_effective")
        },
        "calibration": {
            name: (
                {key: v[key] for key in ("brier", "brier_vs_soft_target", "continuations")}
                if isinstance(v, dict) and "brier" in v
                else v
            )
            for name, v in calib.items()
            if name != "notice"
        },
        "evaluation": {
            "ranker": summarize(per_seed),
            "rule": summarize(rule),
            "ranker_minus_rule": paired_differences(per_seed, rule),
            "policy_fallbacks": policy.counts,
        },
        "checkpoint": str(run.path / "checkpoints" / "ranker.pt"),
    }
    if backend == "mock":
        summary["notice"] = MOCK_NOTICE
    run.write_json("summary.json", summary)
    if not args.quiet:
        print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
