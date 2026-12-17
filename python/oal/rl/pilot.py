"""Experiment D of protocol OAL-CPU-01: equal-interaction RL pilots on the native engine.

docs/preregistration.md, section 5, with the protocol's rulings of 14 December 2026. Three
methods (Independent Double DQN, IPPO, recurrent IPPO) train against randomized split parents
drawn from the equal-weight mixture of Experiment A's nine primary conditions
(`oal.rl.mixture`), all three island nodes controlled with shared weights and separate local
observations, terminal split-delivery-share reward, discount 1, 16 episodes per wave, two
torch threads per trainer, the checked-in hyperparameters with no search, and 1,000,000
submitted decisions per run with the first complete wave at or past the target as the only
stopping rule.

Modes, each with its own seeds (checked against experiments/program/seeds.toml):

``pilot``
    Trainer seeds 3101-3103, training parents from ``derive_seeds(trainer, wave, slot)`` (the
    registered RL interaction stream), evaluation on the 256 RL-evaluation parents
    400000-400255. The scored run; started only from ``experiments/program/run_d.sh pilot``.
``calibrate``
    20,000 decisions per method through the full training path on integration parents, with
    the unregistered trainer seed 3999. Weights are discarded. Prints end-to-end decisions per
    second, the time split and the projected wall time of the nine-run matrix.
``harness``
    A shortened end-to-end check on integration parents with an unregistered trainer seed.
    Never touches trainer seeds 3101-3103 or the 256 evaluation parents.

    python -m oal.rl.pilot calibrate --out DIR [--decisions 20000]
    python -m oal.rl.pilot harness   --out DIR [--decisions N] [--trainer-seed 3999]
    python -m oal.rl.pilot pilot     --out DIR [--tier full|3101-3102|3101] [--cap-min M]
    python -m oal.rl.pilot train ...   (one run; used by the three commands above)

The pilot is uncapped (rulings G and H of docs/amendments-before-freeze.md): without
``--cap-min`` no deadline reaches a trainer, and every run stops only at the first complete
16-episode wave reaching 1,000,000 submitted decisions. ``--cap-min`` exists only for a
documented contingency (run_all.sh passes its window less three minutes); it must be positive,
and a block whose deadline has passed before it starts is not started.

A run directory is resumable: rerunning the same command continues from
``checkpoints/latest.pt`` after checking the run's fingerprint (commit, native module, `oal`
binary, families, layout, resolved configuration and seeds). A run stopped by its wall-clock
cap is checkpointed and marked ``incomplete``; an incomplete run is never evaluated on the
evaluation parents. A pilot-mode run trains to the registered 1,000,000 decisions and no
other budget. The pilot's R* rows, plan and restart check carry the build fields BUILD_KEYS
and are recomputed when they do not match the current build; a restart check that is not
equivalent blocks the pilot before anything touches the 256 evaluation parents.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

STUDY_STATUS = "pilot"
METHODS = ("ddqn", "ippo", "rippo")
METHOD_NAMES = {
    "ddqn": "Independent Double DQN",
    "ippo": "IPPO",
    "rippo": "Recurrent IPPO",
}
BUDGET = 1_000_000
CALIBRATION_DECISIONS = 20_000
EPISODES_PER_WAVE = 16
TORCH_THREADS = 2
HARNESS_TRAINER_SEED = 3999
# Integration parents (namespace `integration`, 1000-1999): training-stream parents for the
# calibration and the harness check, and a disjoint tail for the harness evaluation.
INTEGRATION_TRAIN = (1000, 1936)
INTEGRATION_EVAL = (1936, 2000)
CHECKPOINT_EVERY = 50  # waves
# Threads stepping the per-parent engines of a wave (they release the GIL). The trainer's
# torch threads idle while the engines step, so a trainer stays near two busy cores.
STEP_WORKERS = 2
# Prefetch threads of each trainer's training and evaluation manifest sources.
MANIFEST_WORKERS = 1
EVAL_MANIFEST_WORKERS = 1


def thread_layout() -> dict[str, int]:
    """Every thread pool the pilot configures, idle or busy (ruling G's 20-thread total ceiling
    counts them all): per trainer process its torch pool (the main thread included), its engine
    step workers and the prefetch threads of its two manifest sources; the orchestrating process
    keeps the torch pool of its in-process restart check while the three trainers run."""
    per = TORCH_THREADS + STEP_WORKERS + MANIFEST_WORKERS + EVAL_MANIFEST_WORKERS
    return {
        "trainers": len(METHODS),
        "per_trainer": per,
        "orchestrator": TORCH_THREADS,
        "total": len(METHODS) * per + TORCH_THREADS,
    }


EVAL_NAMESPACE = "rl_eval_pilot"
# The build every pilot artifact is bound to (amendment 1: "Bind rows, manifests and invocation
# histories to frozen inputs. Only matching rows usable."). R* rows carry these fields, the
# plan and the restart check carry them, and every run's fingerprint contains them.
BUILD_KEYS = (
    "git_commit",
    "oal_engine_sha256",
    "schema_digest",
    "oal_bin_sha256",
    "families_sha256",
)


class PilotBlocked(RuntimeError):
    """The registered pilot may not train (D row: a restart mismatch blocks the pilot)."""


class PilotRefused(ValueError, RuntimeError):
    """The pilot refuses before doing anything: a dirty tree, an unknown tier or a cap that is
    not positive (exit 2, never retried)."""


class PilotCrashed(RuntimeError):
    """A trainer of a block failed as infrastructure (a crash, a kill, an out-of-memory exit):
    the pilot exits 1 so the launcher retries with identical inputs and every run resumes from
    its checkpoint. A run stopped by a contingency's cap is not a crash."""


def crashed_runs(results: list[dict]) -> list[dict]:
    """Runs of a block whose trainer did not finish as a trainer finishes: a non-zero exit, or
    no summary of a complete run or of a run stopped by the cap (``incomplete``). Blocks the
    pilot never started (``not started``, past a cap) are not runs."""
    return [
        r
        for r in results
        if r.get("status") != "not started"
        and (r.get("exit_code") != 0 or r.get("status") not in ("complete", "incomplete"))
    ]


# ---------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------


def registry() -> dict:
    from oal.program import seeds

    return seeds.load()


def registered_trainer_seeds(reg: dict | None = None) -> tuple[int, ...]:
    reg = reg or registry()
    for e in reg.get("stream", []):
        if e["name"] == "rl_interactions":
            return tuple(int(s) for s in e["trainer_seeds"])
    raise KeyError("no rl_interactions stream in the registry")


def _tiers() -> dict[str, tuple[int, ...]]:
    """Reduced tiers of the drop order (rulings, run plan, drop order 3): matched three-method
    blocks of every registered trainer seed, of the first two and of the first, read from the
    seed registry (never a copy of it); named after the registered design. Smaller tiers are
    incomplete pilots."""
    s = registered_trainer_seeds()
    return {"full": s, "3101-3102": s[:2], "3101": s[:1]}


TIERS = _tiers()


def namespace(name: str, reg: dict | None = None) -> list[int]:
    from oal.program import seeds

    return [int(s) for s in seeds.expand(reg or registry(), name)]


def evaluation_parents(mode: str, n: int | None = None) -> list[int]:
    """The evaluation parents of a mode. The pilot always uses all 256."""
    if mode == "pilot":
        parents = namespace(EVAL_NAMESPACE)
        if n is not None and n != len(parents):
            raise ValueError("the pilot evaluates on all 256 RL-evaluation parents")
        return parents
    lo, hi = INTEGRATION_EVAL
    integ = set(namespace("integration"))
    parents = [s for s in range(lo, hi) if s in integ]
    return parents if n is None else parents[:n]


def integration_stream(wave: int, n: int) -> np.ndarray:
    """Training parents for calibration and harness runs: integration parents in order."""
    lo, hi = INTEGRATION_TRAIN
    span = hi - lo
    return np.array([lo + (wave * n + i) % span for i in range(n)], np.uint64)


def check_budget(mode: str, budget: int) -> None:
    """A pilot-mode run trains to the registered budget and no other (drop order 3: never run a
    shortened demonstration on the registered trainer seeds or the 256 evaluation parents)."""
    if mode == "pilot" and int(budget) != BUDGET:
        raise ValueError(
            f"a pilot run trains to the registered {BUDGET:,} submitted decisions, not "
            f"{int(budget):,}; a shortened run is a harness check (use harness mode)"
        )


def check_seeds(mode: str, trainer_seed: int, eval_parents: list[int]) -> None:
    """Seed separation (ruling 7 and the drop order): the registered trainer seeds and the 256
    evaluation parents belong to the pilot alone; calibration and harness runs use an
    unregistered trainer seed and integration parents."""
    reg = registry()
    registered = set(registered_trainer_seeds(reg))
    pilot_eval = set(namespace(EVAL_NAMESPACE, reg))
    integ = set(namespace("integration", reg))
    if mode == "pilot":
        if trainer_seed not in registered:
            raise ValueError(f"pilot trainer seeds are {sorted(registered)}, not {trainer_seed}")
        if sorted(eval_parents) != sorted(pilot_eval):
            raise ValueError("the pilot evaluates on exactly the 256 RL-evaluation parents")
        return
    if mode not in ("calibrate", "harness"):
        raise ValueError(f"unknown mode {mode!r}")
    if trainer_seed in registered:
        raise ValueError(
            f"trainer seed {trainer_seed} is registered for the pilot; a {mode} run must use "
            "an unregistered seed such as 3999"
        )
    if pilot_eval & set(eval_parents):
        raise ValueError(f"a {mode} run never touches the 256 RL-evaluation parents")
    if not set(eval_parents) <= integ:
        raise ValueError(f"a {mode} run evaluates on integration parents only")
    train = set(range(*INTEGRATION_TRAIN))
    if train & set(eval_parents):
        raise ValueError("harness evaluation parents overlap its training parents")


# ---------------------------------------------------------------------------------------------
# Configuration and fingerprint
# ---------------------------------------------------------------------------------------------


def method_config(algo: str, budget: int):
    """The checked-in configuration of a method with only the protocol's fixed settings
    applied: 16 episodes per wave, the transition budget as the only stopping rule, two torch
    threads. No other field is changed (no hyperparameter search)."""
    from oal.rl import TRAINERS

    cls = TRAINERS[algo].config_cls
    cfg = cls(
        episodes_per_wave=EPISODES_PER_WAVE,
        max_transitions=int(budget),
        max_episodes=None,
        threads=TORCH_THREADS,
        checkpoint_every=0,
    )
    if getattr(cfg, "gamma", 1.0) != 1.0:
        raise ValueError("the protocol fixes discount 1")
    return cfg


def module_fingerprint() -> dict[str, Any]:
    import oal_engine

    from oal.program.freeze import native_sha256

    return {
        "oal_engine": str(Path(oal_engine.__file__).parent),
        "oal_engine_sha256": native_sha256(oal_engine.__file__),
        "schema_digest": str(oal_engine.schema_digest()),
    }


def build_fingerprint(source) -> dict[str, Any]:
    """The build fields (BUILD_KEYS) of this process and `source`'s binary and families."""
    mod = module_fingerprint()
    return {
        "git_commit": git_state()["git_commit"],
        "oal_engine_sha256": mod["oal_engine_sha256"],
        "schema_digest": mod["schema_digest"],
        "oal_bin_sha256": source.binary_sha256,
        "families_sha256": source.families_sha256,
    }


def bound_to(record: dict | None, build: dict[str, Any]) -> bool:
    """Whether `record` (an R* row, a plan, a restart check's `build`) carries exactly `build`."""
    return record is not None and all(record.get(k) == build[k] for k in BUILD_KEYS)


def git_state() -> dict[str, Any]:
    from oal.train.common import git_commit

    root = Path(__file__).resolve().parents[3]
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        dirty = "unknown"
    return {"git_commit": git_commit(), "git_dirty": bool(dirty)}


def fingerprint(
    algo: str, trainer_seed: int, mode: str, budget: int, eval_parents, source
) -> dict[str, Any]:
    """Everything a resumed run must match (amendment 1)."""
    from oal.rl.mixture import CONDITION_TAG, ISLAND, PRIMARY_CONDITIONS

    return {
        "protocol": "OAL-CPU-01",
        "experiment": "D",
        "mode": mode,
        "algo": algo,
        "trainer_seed": int(trainer_seed),
        "budget": int(budget),
        "config": asdict(method_config(algo, budget)),
        "conditions": [list(c) for c in PRIMARY_CONDITIONS],
        "condition_tag": CONDITION_TAG,
        "training_stream": "derive_seeds" if mode == "pilot" else "integration",
        "controlled_roles": list(ISLAND),
        "uncontrolled_rule": rstar_spec(),
        "eval_parents": [int(s) for s in eval_parents],
        "oal_bin_sha256": source.binary_sha256,
        "families_sha256": source.families_sha256,
        **module_fingerprint(),
        "git_commit": git_state()["git_commit"],
    }


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


def label_rows(rows: list[dict], **labels) -> list[dict]:
    return [{**r, **labels} for r in rows]


def evaluate_rule(rule: str, parents: list[int], source, batch: int = EPISODES_PER_WAVE):
    """Every node decided inside Rust by `rule`, on each parent under its keyed condition."""
    from oal.rl.mixture import MixtureEnv

    out: dict[int, dict] = {}
    envs: dict[int, MixtureEnv] = {}
    for start in range(0, len(parents), batch):
        chunk = parents[start : start + batch]
        env = envs.setdefault(len(chunk), MixtureEnv(len(chunk), source, controlled=[], rule=rule))
        if len(env.reset(np.array(chunk, np.uint64))):
            raise RuntimeError("a rule-only environment exposed decision rows")
        res = env.outcomes()
        for i in range(len(res.get("episode", []))):
            row = {k: _plain(v[i]) for k, v in res.items() if k != "decision_outcomes"}
            slot = row.pop("episode")
            row["seed"] = int(chunk[slot])
            row.update(transitions=0, policy_fallbacks=0, applied_mismatch=0)
            out[int(chunk[slot])] = row
    missing = [p for p in parents if p not in out]
    if missing:
        raise RuntimeError(f"no outcome for parents {missing[:5]}")
    return [out[p] for p in parents]


def _plain(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def evaluate_policy(policy, parents: list[int], source) -> list[dict]:
    """Greedy evaluation of a learned policy on the island, R* on every other node."""
    from oal.rl.mixture import mixture_factory
    from oal.train.evaluate import evaluate

    return evaluate(
        policy,
        mixture_factory(source, rule=rstar_spec()),
        parents,
        episodes_per_batch=EPISODES_PER_WAVE,
    )


def read_jsonl(path: Path) -> list[dict]:
    """Every row of a JSON-lines file. A last line cut short by a kill (no newline after it)
    is skipped; a line that does not parse anywhere else is refused."""
    if not path.is_file():
        return []
    text = path.read_text()
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not text.endswith("\n"):
                continue
            raise ValueError(f"{path} line {i + 1} is not JSON") from None
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=_json_default) + "\n")
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------


def _cpu_seconds() -> float:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_labels(mode: str, complete: bool) -> dict[str, str]:
    """Every row carries study_status "pilot"; `evidence` says what kind of pilot evidence the
    row is (ruling 7 and the D boundary: shortened or unfinished training is a harness check)."""
    if mode == "pilot" and complete:
        completeness = "complete"
    elif mode == "pilot":
        completeness = "incomplete"
    else:
        completeness = "calibration" if mode == "calibrate" else "harness_check"
    return {
        "study_status": STUDY_STATUS,
        "evidence": "simulated" if mode == "pilot" else "harness check",
        "completeness": completeness,
        "backend": "native",
    }


def train_run(
    algo: str,
    trainer_seed: int,
    mode: str,
    out: Path,
    budget: int,
    eval_parents: list[int],
    deadline: float | None = None,
    oal_bin: str | None = None,
    eval_cache: Path | None = None,
    discard_weights: bool = False,
    log=print,
    clock=time.time,
) -> dict[str, Any]:
    """Train one method from one trainer seed to the budget (or the deadline), then evaluate
    the initial and final policies greedily on `eval_parents`. Resumes from the run's latest
    checkpoint when one exists and the fingerprint matches."""
    import torch

    from oal.rl import TRAINERS, load_policy
    from oal.rl.mixture import ManifestSource, mixture_factory

    torch.set_num_threads(TORCH_THREADS)
    check_budget(mode, budget)
    check_seeds(mode, trainer_seed, eval_parents)
    out = Path(out)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    cpu_start = _cpu_seconds()
    source = ManifestSource(oal_bin, workers=MANIFEST_WORKERS)
    eval_source = ManifestSource(oal_bin, workers=EVAL_MANIFEST_WORKERS, cache_dir=eval_cache)
    fp = fingerprint(algo, trainer_seed, mode, budget, eval_parents, source)
    cls = TRAINERS[algo]
    factory = mixture_factory(source, rule=rstar_spec(), step_workers=STEP_WORKERS)
    latest = out / "checkpoints" / "latest.pt"
    progress_path = out / "progress.json"
    if latest.is_file():
        saved = json.loads((out / "config.json").read_text())
        if saved.get("fingerprint") != fp:
            diff = sorted(
                k
                for k in set(fp) | set(saved.get("fingerprint", {}))
                if fp.get(k) != saved.get("fingerprint", {}).get(k)
            )
            raise PilotRefused(f"{out}: refusing to resume, the fingerprint differs in {diff}")
        trainer = cls.from_checkpoint(latest, factory)
        # Missing only after a kill between the first checkpoint and its progress file.
        progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
        # A restart is training taken up again. A run whose training had finished (its final
        # checkpoint written, or its progress saying so) redoes no training when its block is
        # launched again: at most its evaluation.
        trained = (out / "checkpoints" / "final.pt").is_file() or progress.get("status") in (
            "trained",
            "complete",
        )
        progress["restarts"] = int(progress.get("restarts", 0)) + (0 if trained else 1)
        kept = [r for r in read_jsonl(out / "metrics.jsonl") if r["wave"] <= trainer.wave]
        write_jsonl(out / "metrics.jsonl", kept)
        log(f"[{algo} {trainer_seed}] resumed at wave {trainer.wave}, {trainer.transitions} dec")
    else:
        cfg = method_config(algo, budget)
        trainer = cls(factory, cfg, trainer_seed)
        trainer.save(out / "checkpoints" / "init.pt")
        progress = {
            "restarts": 0,
            "wall_s": 0.0,
            "cpu_s": 0.0,
            "serialization_s": 0.0,
            "timing": {},
        }
        write_json(
            out / "config.json",
            {
                "fingerprint": fp,
                "resolved_config": asdict(trainer.config),
                "method": METHOD_NAMES[algo],
                "hyperparameter_search": "none: checked-in defaults (mock-tuned, not native)",
                "reward": "terminal split delivery share; zero intermediate reward",
                "discount": 1.0,
                "controlled": "all island nodes, shared weights, separate local observations",
                **git_state(),
            },
        )
        write_jsonl(out / "metrics.jsonl", [])
    if mode != "pilot":
        trainer.seed_stream = integration_stream
    base_timing = {k: float(v) for k, v in progress.get("timing", {}).items()}
    serial = float(progress.get("serialization_s", 0.0))
    wall0, cpu0 = float(progress.get("wall_s", 0.0)), float(progress.get("cpu_s", 0.0))
    status = "running"

    def timing_now() -> dict[str, float]:
        t = {k: base_timing.get(k, 0.0) + v for k, v in trainer.timing.items()}
        env_t = getattr(trainer.env, "timing", {})
        for k, v in env_t.items():
            t[f"env_{k}"] = base_timing.get(f"env_{k}", 0.0) + v
        t["serialization"] = serial
        return t

    def checkpoint() -> None:
        nonlocal serial
        t0 = time.perf_counter()
        trainer.save(latest)
        serial += time.perf_counter() - t0
        write_json(
            progress_path,
            {
                "restarts": progress["restarts"],
                "wave": trainer.wave,
                "transitions": trainer.transitions,
                "wall_s": wall0 + time.perf_counter() - t_start,
                "cpu_s": cpu0 + _cpu_seconds() - cpu_start,
                "serialization_s": serial,
                "timing": timing_now(),
                "peak_rss_mib": max(_peak_rss_mib(), float(progress.get("peak_rss_mib", 0))),
                "status": status,
            },
        )

    labels = run_labels(mode, complete=False)
    while not trainer.finished():
        if deadline is not None and clock() >= deadline:
            status = "incomplete"
            break
        m = trainer.timed_iteration()
        t0 = time.perf_counter()
        row = {
            **m,
            **trainer.last_wave_stats,
            "algo": algo,
            "trainer_seed": trainer_seed,
            "wall_s": round(wall0 + time.perf_counter() - t_start, 3),
            **labels,
        }
        with (out / "metrics.jsonl").open("a") as fh:
            fh.write(json.dumps(row, sort_keys=True, default=_json_default) + "\n")
        serial += time.perf_counter() - t0
        if trainer.wave % CHECKPOINT_EVERY == 0:
            checkpoint()
        if trainer.wave % 10 == 0:
            log(
                f"[{algo} {trainer_seed}] wave {trainer.wave} decisions {trainer.transitions} "
                f"share {m.get('train_share', float('nan')):.3f}"
            )
    if status != "incomplete":
        status = "trained"
    checkpoint()
    complete = status == "trained"
    train_wall = wall0 + time.perf_counter() - t_start
    if complete and not (out / "checkpoints" / "final.pt").is_file():
        shutil.copyfile(latest, out / "checkpoints" / "final.pt.tmp")
        (out / "checkpoints" / "final.pt.tmp").replace(out / "checkpoints" / "final.pt")

    evaluation: dict[str, Any] = {}
    eval_s = 0.0
    if complete:
        labels = run_labels(mode, complete=True)
        for tag in ("init", "final"):
            path = out / f"eval_{tag}.jsonl"
            rows = read_jsonl(path)
            if len(rows) != len(eval_parents) or [r["seed"] for r in rows] != list(eval_parents):
                t0 = time.perf_counter()
                pol = load_policy(out / "checkpoints" / f"{tag}.pt", greedy=True)
                rows = label_rows(
                    evaluate_policy(pol, eval_parents, eval_source),
                    policy=f"{algo}-{tag}",
                    algo=algo,
                    trainer_seed=trainer_seed,
                    checkpoint=tag,
                    **labels,
                )
                eval_s += time.perf_counter() - t0
                write_jsonl(path, rows)
            share = np.array([r["split_share"] for r in rows], float)
            evaluation[tag] = {"n": len(rows), "mean_split_share": float(share.mean())}
        status = "complete"
    elapsed = wall0 + time.perf_counter() - t_start
    timing = timing_now()
    totals = _metric_totals(read_jsonl(out / "metrics.jsonl"))
    summary = {
        "algo": algo,
        "method": METHOD_NAMES[algo],
        "trainer_seed": trainer_seed,
        "mode": mode,
        "status": status,
        "stopping_rule": "transitions",
        "budget_transitions": budget,
        "transitions": trainer.transitions,
        "overshoot": trainer.transitions - budget,
        "episodes": trainer.episodes,
        "waves": trainer.wave,
        "gradient_updates": trainer.updates,
        "train_wall_s": train_wall,
        "eval_wall_s": eval_s,
        "elapsed_s": elapsed,
        "cpu_s": cpu0 + _cpu_seconds() - cpu_start,
        "peak_rss_mib": max(_peak_rss_mib(), float(progress.get("peak_rss_mib", 0))),
        "decisions_per_s": trainer.transitions / train_wall if train_wall > 0 else None,
        "timing_s": timing,
        "restarts": progress["restarts"],
        "manifests_generated": source.generated,
        "training_totals": totals,
        "evaluation": evaluation,
        "eval_parents": len(eval_parents),
        **run_labels(mode, complete),
    }
    write_json(out / "summary.json", summary)
    if discard_weights:
        for p in (out / "checkpoints").glob("*.pt"):
            p.unlink()
        summary["weights"] = "discarded"
        write_json(out / "summary.json", summary)
    source.close()
    eval_source.close()
    return summary


def _metric_totals(rows: list[dict]) -> dict[str, int]:
    keys = (
        "wave_decisions",
        "wave_episodes",
        "applied_mismatch",
        "applied_none",
        "proposed_abstain",
        "no_valid_slot",
        "engine_fallbacks",
        "stale_choices",
        "timed_out",
        "hard_violations",
    )
    return {k: int(sum(int(r.get(k, 0)) for r in rows)) for k in keys}


# ---------------------------------------------------------------------------------------------
# Orchestration: three runs at a time, one per method
# ---------------------------------------------------------------------------------------------


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = str(TORCH_THREADS)
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("GOMP_SPINCOUNT", "0")
    env["RAYON_NUM_THREADS"] = "1"
    return env


def run_block(
    trainer_seed: int,
    mode: str,
    root: Path,
    budget: int,
    eval_n: int | None,
    deadline: float | None,
    oal_bin: str | None,
    eval_cache: Path,
    discard: bool = False,
) -> list[dict]:
    """The three methods from one trainer seed, concurrently, as separate processes."""
    procs = []
    for algo in METHODS:
        out = root / "runs" / f"{algo}-{trainer_seed}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "oal.rl.pilot",
            "train",
            "--algo",
            algo,
            "--trainer-seed",
            str(trainer_seed),
            "--mode",
            mode,
            "--decisions",
            str(budget),
            "--out",
            str(out),
            "--eval-cache",
            str(eval_cache),
        ]
        if eval_n is not None:
            cmd += ["--eval-parents", str(eval_n)]
        if deadline is not None:
            cmd += ["--deadline", repr(deadline)]
        if oal_bin:
            cmd += ["--oal-bin", str(oal_bin)]
        if discard:
            cmd += ["--discard-weights"]
        log = (out / "train.log").open("a")
        procs.append(
            (
                algo,
                out,
                subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_child_env()),
                log,
            )
        )
    results = []
    for algo, out, p, log in procs:
        code = p.wait()
        log.close()
        s = (
            json.loads((out / "summary.json").read_text())
            if (out / "summary.json").is_file()
            else {"algo": algo, "trainer_seed": trainer_seed, "status": "failed"}
        )
        s["exit_code"] = code
        results.append(s)
    return results


def rstar_spec() -> str:
    from oal.program.seeds import REPO

    d = json.loads((REPO / "experiments" / "program" / "frozen" / "rstar.json").read_text())
    if d.get("schema") != "oal.program.a.rstar/1" or not isinstance(d.get("rstar"), str):
        raise ValueError("frozen/rstar.json: expected schema oal.program.a.rstar/1 with `rstar`")
    return d["rstar"]


def _measure_eval(rule: str, parents: list[int], oal_bin, cache: Path) -> dict[str, float]:
    from oal.rl.mixture import ManifestSource

    src = ManifestSource(oal_bin, workers=1, cache_dir=cache)
    t0 = time.perf_counter()
    evaluate_rule(rule, parents, src)
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    evaluate_rule(rule, parents, src)
    warm = time.perf_counter() - t0
    src.close()
    return {"episodes": len(parents), "cold_s": cold, "warm_s": warm}


def projection(summaries: list[dict], rule_probe: dict, budget: int) -> dict:
    """Projected wall time of the nine-run matrix from the calibration, three runs at a time.

    Per method: `budget / end-to-end decisions per second` for training (measured with the
    three methods running concurrently, as the pilot runs them), plus the greedy evaluation of
    the initial and final policies on 256 parents at the calibration's measured seconds per
    evaluation episode. A block takes its slowest method; the matrix is three blocks plus one
    rule evaluation of the 256 parents.
    """
    per_method = {}
    for s in summaries:
        rate = s["decisions_per_s"]
        ev = s.get("eval_probe", {})
        ev_per_ep = ev.get("warm_s", 0.0) / max(1, ev.get("episodes", 1))
        train_s = budget / rate if rate else float("inf")
        eval_s = 2 * 256 * ev_per_ep
        per_method[s["algo"]] = {
            "decisions_per_s": rate,
            "train_s": train_s,
            "eval_s": eval_s,
            "run_s": train_s + eval_s,
        }
    block = max(v["run_s"] for v in per_method.values())
    rule_s = 256 * rule_probe["cold_s"] / max(1, rule_probe["episodes"])
    return {
        "per_method": per_method,
        "block_s": block,
        "rule_eval_s": rule_s,
        "matrix_three_at_a_time_s": 3 * block + rule_s,
        "matrix_nine_at_once_s_unmeasured": block + rule_s,
    }


def calibrate(root: Path, decisions: int, oal_bin, trainer_seed: int) -> dict:
    """20,000 decisions per method on integration parents through the full training path,
    the three methods concurrently as in the pilot; weights discarded (ruling 7)."""
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "manifests"
    t0 = time.perf_counter()
    eval_n = 32
    summaries = run_block(
        trainer_seed, "calibrate", root, decisions, eval_n, None, oal_bin, cache, discard=True
    )
    wall = time.perf_counter() - t0
    for s in summaries:
        if s.get("status") != "complete":
            raise RuntimeError(f"calibration run failed: {s}")
        s["eval_probe"] = {"episodes": 2 * eval_n, "warm_s": s["eval_wall_s"]}
    rule_probe = _measure_eval(rstar_spec(), evaluation_parents("harness", eval_n), oal_bin, cache)
    proj = projection(summaries, rule_probe, BUDGET)
    report = {
        "measured": "this machine, this commit",
        "label": "measured (calibration; weights discarded)",
        "study_status": STUDY_STATUS,
        "decisions_per_method": decisions,
        "trainer_seed": trainer_seed,
        "training_parents": "integration 1000-1935",
        "threads": {
            "torch_per_trainer": TORCH_THREADS,
            "trainers": len(METHODS),
            "manifest_workers_per_trainer": MANIFEST_WORKERS,
            "eval_manifest_workers_per_trainer": EVAL_MANIFEST_WORKERS,
            "engine_step_threads_per_trainer": STEP_WORKERS,
            "engine_workers_per_parent": 1,
            "configured_pools_total": thread_layout()["total"],
        },
        "block_wall_s": wall,
        "load_average": os.getloadavg(),
        "cpu_count": os.cpu_count(),
        "runs": summaries,
        "rule_eval_probe": rule_probe,
        "projection": proj,
        **git_state(),
    }
    write_json(root / "calibration.json", report)
    return report


def print_calibration(report: dict) -> None:
    print("Experiment D calibration (measured on this machine, this commit; weights discarded)")
    print(
        f"load average {tuple(round(x, 1) for x in report['load_average'])}, "
        f"{report['cpu_count']} logical CPUs, three trainers concurrently"
    )
    head = (
        "method",
        "decisions",
        "wall s",
        "dec/s",
        "env s",
        "  gen wait",
        "  construct",
        "  engine",
        "infer s",
        "optim s",
        "serial s",
        "peak MiB",
    )
    print(" | ".join(head))
    for s in report["runs"]:
        t = s["timing_s"]
        print(
            " | ".join(
                [
                    s["algo"],
                    str(s["transitions"]),
                    f"{s['train_wall_s']:.1f}",
                    f"{s['decisions_per_s']:.0f}",
                    f"{t.get('environment', 0):.1f}",
                    f"{t.get('env_generate_wait', 0):.1f}",
                    f"{t.get('env_construct', 0):.1f}",
                    f"{t.get('env_engine', 0):.1f}",
                    f"{t.get('inference', 0):.1f}",
                    f"{t.get('optimization', 0):.1f}",
                    f"{t.get('serialization', 0):.1f}",
                    f"{s['peak_rss_mib']:.0f}",
                ]
            )
        )
    p = report["projection"]
    for algo, v in p["per_method"].items():
        print(
            f"projected {algo}: train {v['train_s'] / 60:.1f} min + evaluation "
            f"{v['eval_s'] / 60:.1f} min for 1,000,000 decisions"
        )
    print(
        f"projected nine-run matrix, three at a time "
        f"({thread_layout()['total']} configured threads): "
        f"{p['matrix_three_at_a_time_s'] / 60:.1f} min"
    )
    print(
        f"if all nine ran at once ({9 * thread_layout()['per_trainer']} configured threads, "
        "above the 20-thread ceiling; a departure from 'three concurrent', "
        f"contention unmeasured): {p['matrix_nine_at_once_s_unmeasured'] / 60:.1f} min"
    )


def first_deadline(root: Path, tier: str, cap_min: float | None) -> float | None:
    """The training deadline of a capped pilot: ``cap_min`` minutes from the first launch
    given that cap, kept in ``plan.json``. A retry of a crashed pilot (the launcher's, with
    identical inputs, so the same ``--cap-min``) keeps the first launch's deadline instead of
    counting the cap again from its own start, which would push the trainers past the end of
    the contingency window. A new cap (``run_all.sh`` resumed later passes what is left of the
    window) counts from now. None when uncapped."""
    if cap_min is None:
        return None
    try:
        old = json.loads((root / "plan.json").read_text())
    except (OSError, ValueError):
        old = None
    if (
        isinstance(old, dict)
        and old.get("tier") == tier
        and old.get("cap_min") == cap_min
        and isinstance(old.get("deadline"), (int, float))
    ):
        return float(old["deadline"])
    return time.time() + 60 * cap_min


def pilot(root: Path, tier: str, cap_min: float | None, oal_bin) -> dict:
    """The registered pilot: the checkpoint restart check, R* on the 256 parents, then the
    tier's matched blocks in seed order, three runs at a time. Uncapped unless ``cap_min``
    (a contingency only, positive): a run stopped by the cap is checkpointed and incomplete,
    and a block is not started once the deadline has passed. A retry with the same cap keeps
    the first launch's deadline (:func:`first_deadline`).

    R* rows and the restart check are reused only when they carry this build's fingerprint
    (BUILD_KEYS) and the frozen R*; otherwise they are recomputed. A restart check that is not
    equivalent blocks the pilot (PilotBlocked) before any registered trainer seed is used."""
    from oal.rl.mixture import ManifestSource

    if tier not in TIERS:
        raise PilotRefused(f"tier must be one of {sorted(TIERS)}")
    if cap_min is not None and not cap_min > 0:
        raise PilotRefused(
            f"--cap-min {cap_min}: a contingency's training cap must be positive; without a "
            "positive remainder D does not start training (ruling G)"
        )
    if git_state()["git_dirty"] and os.environ.get("OAL_ALLOW_DIRTY") != "1":
        raise PilotRefused("the pilot runs on a frozen commit; the work tree has changes")
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "manifests"
    parents = evaluation_parents("pilot")
    deadline = first_deadline(root, tier, cap_min)
    src = ManifestSource(oal_bin, workers=2, cache_dir=cache)
    build = build_fingerprint(src)
    plan = {
        "protocol": "OAL-CPU-01",
        "experiment": "D",
        "study_status": STUDY_STATUS,
        "tier": tier,
        "trainer_seeds": list(TIERS[tier]),
        "methods": list(METHODS),
        "budget": BUDGET,
        "eval_namespace": EVAL_NAMESPACE,
        "eval_parents": len(parents),
        "cap_min": cap_min,
        "deadline": deadline,
        "uncapped": deadline is None,
        "rstar": rstar_spec(),
        **git_state(),
        **module_fingerprint(),
        **build,
    }
    write_json(root / "plan.json", plan)
    path = root / "restart_check" / "restart_check.json"
    rc = json.loads(path.read_text()) if path.is_file() else None
    if rc is None or not bound_to(rc.get("build"), build) or rc.get("rstar") != plan["rstar"]:
        rc = restart_check(root / "restart_check", oal_bin)
    if rc.get("equivalent") is not True:
        src.close()
        raise PilotBlocked(
            f"{path}: checkpoint restart equivalence failed on this build; the pilot is "
            "blocked before R* or any registered trainer seed touched the 256 evaluation "
            "parents (D row: a restart mismatch makes the results harness checks)"
        )
    old = read_jsonl(root / "rstar.jsonl")
    if [r.get("seed") for r in old] != parents or not all(
        bound_to(r, build) and r.get("rule") == plan["rstar"] for r in old
    ):
        rows = label_rows(
            evaluate_rule(plan["rstar"], parents, src),
            policy="rstar",
            rule=plan["rstar"],
            **run_labels("pilot", True),
            **build,
        )
        write_jsonl(root / "rstar.jsonl", rows)
    src.close()
    results = []
    for seed in TIERS[tier]:
        if deadline is not None and time.time() >= deadline:
            results += [
                {
                    "algo": a,
                    "trainer_seed": seed,
                    "status": "not started",
                    "reason": "the contingency's training cap had passed before this block",
                }
                for a in METHODS
            ]
            continue
        results += run_block(seed, "pilot", root, BUDGET, None, deadline, oal_bin, cache)
        bad = crashed_runs(results)
        if bad:
            # No later block starts: the retry resumes this block's runs from their
            # checkpoints first, so the blocks keep their registered order.
            write_json(root / "runs.json", results)
            what = ", ".join(
                f"{r.get('algo')}-{r.get('trainer_seed')} exit {r.get('exit_code')} "
                f"status {r.get('status')}"
                for r in bad
            )
            if any(r.get("exit_code") == 2 for r in bad):  # a trainer refused to resume
                raise PilotRefused(f"a trainer of block {seed} refused: {what}")
            raise PilotCrashed(
                f"trainer failure in block {seed}: {what}; rerun the same command to resume "
                "every run from its checkpoint"
            )
    write_json(root / "runs.json", results)
    return {"plan": plan, "runs": results}


def restart_check(
    root: Path, oal_bin, trainer_seed: int = HARNESS_TRAINER_SEED, waves: int = 3
) -> dict:
    """Checkpoint restart equivalence on integration parents: per method, `waves` waves
    uninterrupted against one wave, a checkpoint, a fresh trainer from it and the rest."""
    import torch

    from oal.rl import TRAINERS
    from oal.rl.mixture import ManifestSource, mixture_factory

    torch.set_num_threads(TORCH_THREADS)
    check_seeds("harness", trainer_seed, [])
    root.mkdir(parents=True, exist_ok=True)
    src = ManifestSource(oal_bin, workers=1)
    rstar = rstar_spec()
    out = {}
    for algo in METHODS:
        cfg = method_config(algo, budget=10**9)
        a = TRAINERS[algo](mixture_factory(src, rule=rstar), cfg, trainer_seed)
        a.seed_stream = integration_stream
        ma = [a.iteration() for _ in range(waves)]
        b = TRAINERS[algo](mixture_factory(src, rule=rstar), cfg, trainer_seed)
        b.seed_stream = integration_stream
        mb = [b.iteration()]
        path = root / f"restart-{algo}.pt"
        b.save(path)
        c = TRAINERS[algo].from_checkpoint(path, mixture_factory(src, rule=rstar))
        c.seed_stream = integration_stream
        mb += [c.iteration() for _ in range(waves - 1)]
        same_params = all(
            torch.equal(p, q)
            for p, q in zip(a.net.state_dict().values(), c.net.state_dict().values())
        )
        out[algo] = {"waves": waves, "metrics_equal": ma == mb, "parameters_equal": same_params}
        path.unlink()
    res = {
        "trainer_seed": trainer_seed,
        "parents": "integration",
        "methods": out,
        "equivalent": all(v["metrics_equal"] and v["parameters_equal"] for v in out.values()),
        "study_status": STUDY_STATUS,
        "evidence": "harness check",
        "rstar": rstar,
        "build": build_fingerprint(src),
    }
    src.close()
    write_json(root / "restart_check.json", res)
    return res


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m oal.rl.pilot",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="one run")
    t.add_argument("--algo", required=True, choices=METHODS)
    t.add_argument("--trainer-seed", type=int, required=True)
    t.add_argument("--mode", required=True, choices=("pilot", "calibrate", "harness"))
    t.add_argument("--decisions", type=int, default=BUDGET)
    t.add_argument("--out", required=True)
    t.add_argument("--eval-parents", type=int, default=None)
    t.add_argument("--eval-cache", default=None)
    t.add_argument("--deadline", type=float, default=None, help="unix time to stop at")
    t.add_argument("--oal-bin", default=None)
    t.add_argument("--discard-weights", action="store_true")
    c = sub.add_parser("calibrate", help="20,000 decisions per method, weights discarded")
    c.add_argument("--out", required=True)
    c.add_argument("--decisions", type=int, default=CALIBRATION_DECISIONS)
    c.add_argument("--trainer-seed", type=int, default=HARNESS_TRAINER_SEED)
    c.add_argument("--oal-bin", default=None)
    h = sub.add_parser("harness", help="shortened end-to-end check on integration parents")
    h.add_argument("--out", required=True)
    h.add_argument("--decisions", type=int, default=20_000)
    h.add_argument("--trainer-seed", type=int, default=HARNESS_TRAINER_SEED)
    h.add_argument("--eval-parents", type=int, default=64)
    h.add_argument("--oal-bin", default=None)
    p = sub.add_parser("pilot", help="the registered pilot (frozen commit only)")
    p.add_argument("--out", required=True)
    p.add_argument("--tier", default="full", choices=sorted(TIERS))
    p.add_argument(
        "--cap-min",
        type=float,
        default=None,
        help="a contingency's training cap in minutes (positive); none by default: uncapped",
    )
    p.add_argument("--oal-bin", default=None)
    r = sub.add_parser("restart-check", help="checkpoint restart equivalence")
    r.add_argument("--out", required=True)
    r.add_argument("--oal-bin", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "train":
        parents = evaluation_parents(args.mode, args.eval_parents)
        cache = Path(args.eval_cache) if args.eval_cache else None
        try:
            s = train_run(
                args.algo,
                args.trainer_seed,
                args.mode,
                Path(args.out),
                args.decisions,
                parents,
                deadline=args.deadline,
                oal_bin=args.oal_bin,
                eval_cache=cache,
                discard_weights=args.discard_weights,
            )
        except PilotRefused as e:
            print(f"train refused: {e}", file=sys.stderr)
            return 2
        print(json.dumps({k: s[k] for k in ("algo", "trainer_seed", "status", "transitions")}))
        return 0 if s["status"] in ("complete", "incomplete") else 1
    if args.cmd == "calibrate":
        rep = calibrate(Path(args.out), args.decisions, args.oal_bin, args.trainer_seed)
        print_calibration(rep)
        return 0
    if args.cmd == "harness":
        root = Path(args.out)
        res = run_block(
            args.trainer_seed,
            "harness",
            root,
            args.decisions,
            args.eval_parents,
            None,
            args.oal_bin,
            root / "manifests",
        )
        src_parents = evaluation_parents("harness", args.eval_parents)
        from oal.rl.mixture import ManifestSource

        src = ManifestSource(args.oal_bin, workers=1, cache_dir=root / "manifests")
        build = build_fingerprint(src)
        rows = label_rows(
            evaluate_rule(rstar_spec(), src_parents, src),
            policy="rstar",
            rule=rstar_spec(),
            **run_labels("harness", False),
            **build,
        )
        src.close()
        write_jsonl(root / "rstar.jsonl", rows)
        write_json(
            root / "plan.json",
            {
                "protocol": "OAL-CPU-01",
                "experiment": "D",
                "study_status": STUDY_STATUS,
                "tier": "harness",
                "trainer_seeds": [args.trainer_seed],
                "methods": list(METHODS),
                "budget": args.decisions,
                "eval_namespace": "integration",
                "eval_parents": len(src_parents),
                "rstar": rstar_spec(),
                **git_state(),
                **module_fingerprint(),
                **build,
            },
        )
        restart_check(root, args.oal_bin, args.trainer_seed)
        print(json.dumps([{k: s.get(k) for k in ("algo", "status", "transitions")} for s in res]))
        return 0 if all(s.get("status") == "complete" for s in res) else 1
    if args.cmd == "pilot":
        try:
            res = pilot(Path(args.out), args.tier, args.cap_min, args.oal_bin)
        except PilotRefused as e:
            print(f"pilot refused: {e}", file=sys.stderr)
            return 2
        except PilotBlocked as e:
            print(f"blocked: {e}", file=sys.stderr)
            return 3
        except PilotCrashed as e:
            # An infrastructure failure, never a result: the launcher retries (ruling G).
            print(f"pilot: {e}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                [{k: s.get(k) for k in ("algo", "trainer_seed", "status")} for s in res["runs"]]
            )
        )
        return 0
    if args.cmd == "restart-check":
        res = restart_check(Path(args.out), args.oal_bin)
        print(json.dumps(res, indent=2))
        return 0 if res["equivalent"] else 1
    return 2


if __name__ == "__main__":
    # Run the package module, not this __main__ copy: the exception classes other modules
    # raise are the package module's, and only its main() catches them.
    from oal.rl import pilot as _module  # noqa: PLW0406

    raise SystemExit(_module.main())
