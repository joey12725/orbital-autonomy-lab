"""Demonstrations for the numerical ranker from forked continuations.

At sampled decisions of a behaviour run, the generator snapshots the episode
once and forks every eligible candidate under K matched continuations:

    for each valid candidate c and continuation k:
        restore the snapshot, set the continuation's hidden future to salt k,
        apply c at the sampled row, run every later decision with the fixed
        continuation policy to the end, read the outcome.

Continuation k is matched across candidates: same snapshot, same salt, same
continuation policy, so candidates differ only by the forked choice. Salt 0 is
the episode's own future. The outcomes per candidate are averaged into targets:

- `ontime`: fraction of continuations in which the job in hand at the sampled
  decision earned a qualifying on-time receipt,
- `trouble`: fraction in which the node the job was placed on crossed its
  energy reserve,
- `share`: mean split delivery share (and `share_std` across continuations).

Decision sampling is keyed by (config seed, episode seed, node, sequence), so a
rerun produces identical targets. All fork transitions are counted as labeling
cost, separately from the behaviour run.

The continuation policy must be deterministic (it declares `deterministic =
True`: each row's choice depends only on that row), otherwise continuation k
would draw different random choices for different candidates and would not be
matched. A stochastic policy is rejected.

Engine requirements beyond crates/README.md: `observe()` after `restore`,
`outcomes()["decision_outcomes"]`, and optionally `reseed_future`. Without
`reseed_future` the K continuations of a candidate coincide (the continuation
policy is deterministic); the dataset records `k_effective = 1` in that case.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from oal.env import (
    OBS_DTYPES,
    OBS_FIELDS,
    AbstainPolicy,
    DecisionBatch,
    EnvFactory,
    RandomValidPolicy,
    as_act_fn,
    obs_shapes,
    outcome_rows,
)
from oal.mock_env import keyed_uniform

TARGETS = ("ontime", "trouble", "share", "share_std")


@dataclass
class DemoConfig:
    k_continuations: int = 4
    sample_prob: float = 0.25
    seed: int = 0
    behaviour: str = "rule"  # "rule" (abstain to the engine rule) or "random"
    max_samples_per_episode: int | None = None


@dataclass
class DemoDataset:
    """One entry per sampled decision; candidate targets are NaN where not forked."""

    self_job: np.ndarray
    peers: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    valid: np.ndarray
    forked: np.ndarray
    ontime: np.ndarray
    trouble: np.ndarray
    share: np.ndarray
    share_std: np.ndarray
    seed: np.ndarray
    node: np.ndarray
    seq: np.ndarray
    time_us: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.seed.shape[0])

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self.__dict__.items() if k != "meta"}

    def subset(self, idx) -> DemoDataset:
        return DemoDataset(**{k: v[idx] for k, v in self.arrays().items()}, meta=dict(self.meta))

    def save(self, path: str | Path) -> None:
        import json

        np.savez_compressed(path, **self.arrays(), meta=np.array(json.dumps(self.meta)))

    @classmethod
    def load(cls, path: str | Path) -> DemoDataset:
        import json

        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta"}
            meta = json.loads(str(z["meta"]))
        return cls(**arrays, meta=meta)

    def equals(self, other: DemoDataset) -> bool:
        a, b = self.arrays(), other.arrays()
        return a.keys() == b.keys() and all(
            np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a
        )


def _run_to_end(env, act_fn, batch: DecisionBatch, first_override: dict[int, int]) -> int:
    """Step until every slot is done. `first_override` maps a row of `batch` to a
    forced choice. Returns the number of decisions submitted."""
    n = 0
    override = first_override
    while len(batch) > 0:
        choices, _ = act_fn(batch)
        choices = np.asarray(choices, np.int16).copy()
        for i, c in override.items():
            choices[i] = c
        override = {}
        n += len(batch)
        batch = DecisionBatch.coerce(env.step(choices))
    return n


def generate_demonstrations(
    env_factory: EnvFactory,
    seeds,
    config: DemoConfig,
    behaviour_policy: Any = None,
    continuation_policy: Any = None,
) -> DemoDataset:
    """Generate forked-candidate targets on the given episode seeds."""
    if config.k_continuations < 1:
        raise ValueError("k_continuations must be at least 1")
    if behaviour_policy is None:
        if config.behaviour == "rule":
            behaviour_policy = AbstainPolicy()
        elif config.behaviour == "random":
            behaviour_policy = RandomValidPolicy(config.seed)
        else:
            raise ValueError(f"unknown behaviour {config.behaviour!r}")
    behave = as_act_fn(behaviour_policy)
    continuation_policy = continuation_policy or AbstainPolicy()
    if not getattr(continuation_policy, "deterministic", False):
        raise ValueError(
            "the continuation policy must be deterministic (declare deterministic = True); "
            "a stochastic one would give candidates different draws in the same continuation"
        )
    cont = as_act_fn(continuation_policy)
    main = env_factory(1)
    forks: dict[int, Any] = {}
    reseed = None
    rows: dict[str, list] = {
        k: [] for k in (*OBS_FIELDS, "forked", *TARGETS, "seed", "node", "seq", "time_us")
    }
    behaviour_transitions = 0
    fork_transitions = 0
    k_eff = config.k_continuations

    for seed in [int(s) for s in seeds]:
        batch = DecisionBatch.coerce(main.reset(np.array([seed], np.uint64)))
        main.outcomes()
        taken = 0
        while len(batch) > 0:
            sampled = []
            for i in range(len(batch)):
                node, seq = int(batch.keys[i, 1]), int(batch.keys[i, 2])
                if not batch.valid[i].any():
                    continue
                if keyed_uniform(config.seed, seed, node, seq) < config.sample_prob:
                    sampled.append(i)
            if config.max_samples_per_episode is not None:
                sampled = sampled[: max(0, config.max_samples_per_episode - taken)]
            if sampled:
                blob = main.snapshot(0)
                for i in sampled:
                    node, seq = int(batch.keys[i, 1]), int(batch.keys[i, 2])
                    slots = np.flatnonzero(batch.valid[i])
                    n_fork = len(slots) * config.k_continuations
                    if n_fork not in forks:
                        forks[n_fork] = env_factory(n_fork)
                    fenv = forks[n_fork]
                    reseed = getattr(fenv, "reseed_future", None)
                    if reseed is None:
                        k_eff = 1
                    fenv.reset(np.full(n_fork, seed, np.uint64))
                    fenv.outcomes()
                    plan = []
                    for ci, c in enumerate(slots):
                        for k in range(config.k_continuations):
                            j = ci * config.k_continuations + k
                            fenv.restore(j, blob)
                            if reseed is not None:
                                reseed(j, k)
                            plan.append((j, int(c), k))
                    if not hasattr(fenv, "observe"):
                        raise NotImplementedError("the environment must provide observe()")
                    fb = DecisionBatch.coerce(fenv.observe())
                    override = {}
                    for r in range(len(fb)):
                        j = int(fb.keys[r, 0])
                        if int(fb.keys[r, 1]) == node and int(fb.keys[r, 2]) == seq:
                            override[r] = plan[j][1]
                    if len(override) != n_fork:
                        raise RuntimeError("restored forks do not expose the sampled decision")
                    fork_transitions += _run_to_end(fenv, cont, fb, override)
                    outs = {int(o["episode"]): o for o in outcome_rows(fenv.outcomes())}
                    if "decision_outcomes" not in next(iter(outs.values())):
                        raise NotImplementedError("outcomes() must provide decision_outcomes")
                    on = np.full((len(slots), config.k_continuations), np.nan)
                    tr = np.full_like(on, np.nan)
                    sh = np.full_like(on, np.nan)
                    for j, c, k in plan:
                        o = outs[j]
                        ci = int(np.flatnonzero(slots == c)[0])
                        receipt, trouble = o["decision_outcomes"][(node, seq)]
                        on[ci, k], tr[ci, k], sh[ci, k] = (
                            float(receipt),
                            float(trouble),
                            float(o["split_share"]),
                        )
                    menu = batch.valid.shape[1]
                    tgt = {name: np.full(menu, np.nan, np.float32) for name in TARGETS}
                    tgt["ontime"][slots] = on.mean(1)
                    tgt["trouble"][slots] = tr.mean(1)
                    tgt["share"][slots] = sh.mean(1)
                    tgt["share_std"][slots] = sh.std(1)
                    forked = np.zeros(menu, bool)
                    forked[slots] = True
                    for k in OBS_FIELDS:
                        rows[k].append(getattr(batch, k)[i])
                    rows["forked"].append(forked)
                    for name in TARGETS:
                        rows[name].append(tgt[name])
                    rows["seed"].append(seed)
                    rows["node"].append(node)
                    rows["seq"].append(seq)
                    rows["time_us"].append(-1 if batch.time_us is None else int(batch.time_us[i]))
                    taken += 1
            choices, _ = behave(batch)
            behaviour_transitions += len(batch)
            batch = DecisionBatch.coerce(main.step(choices))
        main.outcomes()

    dtypes = {"seed": np.uint64, "node": np.uint64, "seq": np.uint64, "time_us": np.int64}
    arrays = {}
    for k, v in rows.items():
        if v:
            arrays[k] = np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v, dtypes[k])
        else:
            arrays[k] = _empty(k, obs_shapes(main))
    meta = {
        "config": asdict(config),
        "num_seeds": len(list(seeds)),
        "k_effective": k_eff,
        "behaviour_transitions": behaviour_transitions,
        "fork_transitions": fork_transitions,
        "backend": "mock" if getattr(main, "is_mock", False) else "native",
        "schema_digest": getattr(main, "schema_digest", ""),
    }
    return DemoDataset(**arrays, meta=meta)


def _empty(k: str, shapes) -> np.ndarray:
    menu = shapes["valid"][0]
    if k in OBS_FIELDS:
        return np.zeros((0, *shapes[k]), OBS_DTYPES[k])
    if k in ("forked",):
        return np.zeros((0, menu), bool)
    if k in TARGETS:
        return np.zeros((0, menu), np.float32)
    return np.zeros(0, np.int64 if k == "time_us" else np.uint64)
