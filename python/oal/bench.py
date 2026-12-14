"""Throughput of the native batched environment.

    python -m oal.bench [--manifest ../scenarios/split24.toml] [--workers 1,8,24]
                        [--episodes 64,512] [--seed 0] [--json]

For every pair of worker count and batch size, one batch of episodes runs from
reset to the end of every episode under a uniform random choice among each
row's valid menu entries (vectorized numpy, so the policy costs little). The
table reports:

- decisions/s: decision rows submitted to `step` per wall second,
- sim s/wall s: simulated episode seconds (episode end times summed over the
  batch) per wall second,
- the wall time split into the policy (Python), the binding (time inside
  `reset`/`step`/`outcomes` calls minus the core's own time: argument
  conversion, numpy wrapping, the Python adapter) and the Rust core with the
  GIL released (`env.rust_seconds`).

Numbers are measured on the machine that runs the command and depend on it,
on the build profile and on the commit; the header records the host's thread
count and the commit.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from oal.env import make_env

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "scenarios" / "split24.toml"


def random_valid(valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One uniform draw among the valid entries of each row; -1 where none is valid."""
    counts = valid.sum(axis=1)
    k = np.floor(rng.random(len(valid)) * np.maximum(counts, 1)).astype(np.int64)
    idx = np.argmax(np.cumsum(valid, axis=1) > k[:, None], axis=1)
    out = idx.astype(np.int16)
    out[counts == 0] = -1
    return out


def measure(manifest: Path, episodes: int, workers: int, seed: int) -> dict:
    env = make_env(manifest, episodes, workers=workers, backend="native")
    rng = np.random.default_rng(seed)
    seeds = np.arange(seed, seed + episodes, dtype=np.uint64)
    t_env = t_policy = 0.0
    decisions = steps = 0
    sim_us = 0
    t0 = time.perf_counter()
    a = time.perf_counter()
    b = env.reset(seeds)
    t_env += time.perf_counter() - a
    while len(b):
        a = time.perf_counter()
        c = random_valid(b.valid, rng)
        t_policy += time.perf_counter() - a
        decisions += len(b)
        steps += 1
        a = time.perf_counter()
        b = env.step(c)
        out = env.outcomes()
        t_env += time.perf_counter() - a
        sim_us += int(out["end_time_us"].sum())
    wall = time.perf_counter() - t0
    if not env.done.all():
        raise RuntimeError("an episode did not finish")
    rust = float(env.rust_seconds)
    return {
        "workers": workers,
        "episodes": episodes,
        "steps": steps,
        "decisions": decisions,
        "wall_s": wall,
        "decisions_per_s": decisions / wall,
        "sim_s_per_wall_s": sim_us / 1e6 / wall,
        "policy_s": t_policy,
        "binding_s": t_env - rust,
        "rust_s": rust,
        "other_s": wall - t_env - t_policy,
    }


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def ints(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",") if x.strip()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--workers", default="1,8,24")
    p.add_argument("--episodes", default="64,512")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true", help="one JSON object per row instead")
    args = p.parse_args(argv)

    threads = os.cpu_count()
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else threads
    header = (
        f"measured on this machine: {threads} hardware threads ({usable} usable), "
        f"{platform.machine()}, commit {git_commit()}, "
        f"manifest {args.manifest.name}, random valid policy"
    )
    rows = []
    for e in ints(args.episodes):
        for w in ints(args.workers):
            rows.append(measure(args.manifest, e, w, args.seed))
    if args.json:
        for r in rows:
            print(json.dumps({**r, "host_threads": threads, "commit": git_commit()}))
        return 0
    print(header)
    cols = (
        "workers",
        "episodes",
        "decisions",
        "wall s",
        "decisions/s",
        "sim s/wall s",
        "policy s",
        "binding s",
        "rust s",
    )
    print(" | ".join(cols))
    for r in rows:
        print(
            " | ".join(
                [
                    f"{r['workers']}",
                    f"{r['episodes']}",
                    f"{r['decisions']}",
                    f"{r['wall_s']:.3f}",
                    f"{r['decisions_per_s']:,.0f}",
                    f"{r['sim_s_per_wall_s']:,.0f}",
                    f"{r['policy_s']:.3f}",
                    f"{r['binding_s']:.3f}",
                    f"{r['rust_s']:.3f}",
                ]
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
