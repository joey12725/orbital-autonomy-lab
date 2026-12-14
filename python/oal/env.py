"""The Python side of the decision boundary.

This module fixes how learners talk to `oal_engine.BatchEnv` (crates/README.md,
"Tensor layout oal.obs/1" and "Python environment"):

- `DecisionBatch`: one row per pending decision, with the six `oal.obs/1` arrays.
- `BatchEnv`: the Protocol both the native module and `MockSplitEnv` satisfy.
- `make_env`: the native environment when `oal_engine` imports, otherwise the mock.
- `collect_episodes`: turns event-driven decisions into per-node semi-Markov
  transitions with the episode return attached only after the episode ends.

Credit assignment, stated once and implemented in `collect_episodes`:

- One transition is one submitted decision of a node, running through that same
  node's next decision or the end of the episode.
- Each transition stores the observation arrays, the mask, the proposed action,
  the applied action, the elapsed simulated time, the next observation and done.
- The reward is zero for every transition except the last transition of each
  participating node, which receives the episode return R = split delivery share,
  read from `env.outcomes()` after the episode has ended. Undiscounted (gamma = 1).
- No reward ever appears in an observation.
- Every row submitted to `step` is one environment transition. Transitions are
  counted across all nodes.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

OBS_SCHEMA = "oal.obs/1"
SELF_DIM = 32
MAX_PEERS = 4
PEER_DIM = 12
HIST_LEN = 8
HIST_DIM = 8
MAX_CANDIDATES = 8
CAND_DIM = 12
ABSTAIN = -1

OBS_FIELDS = ("self_job", "peers", "history", "candidates", "valid")
OBS_SHAPES = {
    "keys": ((3,), np.uint64),
    "self_job": ((SELF_DIM,), np.float32),
    "peers": ((MAX_PEERS, PEER_DIM), np.float32),
    "history": ((HIST_LEN, HIST_DIM), np.float32),
    "candidates": ((MAX_CANDIDATES, CAND_DIM), np.float32),
    "valid": ((MAX_CANDIDATES,), np.bool_),
}
REQUIRED_OUTCOME_KEYS = (
    "episode",
    "seed",
    "split_share",
    "on_time_share",
    "offered_value",
    "decisions",
    "fallbacks",
    "hard_violations",
    "digest",
)


# ----------------------------------------------------------------------------
# Batches
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DecisionBatch:
    """Rows of pending decisions in `oal.obs/1` layout, sorted by episode, time, node, sequence.

    `time_us` is an extension: the decision time of each row in microseconds,
    or None when the backend does not expose it.
    """

    keys: np.ndarray
    self_job: np.ndarray
    peers: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    valid: np.ndarray
    time_us: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    @classmethod
    def empty(cls) -> DecisionBatch:
        arrays = {k: np.zeros((0, *shape), dt) for k, (shape, dt) in OBS_SHAPES.items()}
        return cls(**arrays, time_us=np.zeros(0, np.int64))

    @classmethod
    def coerce(cls, obj: Any) -> DecisionBatch:
        """Wrap any object exposing the six arrays as attributes (e.g. a native batch)."""
        if isinstance(obj, DecisionBatch):
            return obj
        arrays = {}
        for name, (_, dt) in OBS_SHAPES.items():
            arrays[name] = np.ascontiguousarray(np.asarray(getattr(obj, name)), dtype=dt)
        t = getattr(obj, "time_us", None)
        return cls(**arrays, time_us=None if t is None else np.asarray(t, np.int64))

    def select(self, idx) -> DecisionBatch:
        return DecisionBatch(
            **{k: getattr(self, k)[idx] for k in OBS_SHAPES},
            time_us=None if self.time_us is None else self.time_us[idx],
        )

    def obs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in OBS_FIELDS}

    def validate(self) -> None:
        """Check shapes, dtypes and finiteness against `oal.obs/1`. Raise ValueError."""
        b = len(self)
        for name, (shape, dt) in OBS_SHAPES.items():
            arr = getattr(self, name)
            if arr.shape != (b, *shape):
                raise ValueError(f"{name}: shape {arr.shape}, expected {(b, *shape)}")
            if arr.dtype != dt:
                raise ValueError(f"{name}: dtype {arr.dtype}, expected {np.dtype(dt)}")
            if arr.dtype == np.float32 and not np.isfinite(arr).all():
                raise ValueError(f"{name}: non-finite values")
        if self.time_us is not None and self.time_us.shape != (b,):
            raise ValueError("time_us must have one entry per row")


# ----------------------------------------------------------------------------
# The environment protocol and factory
# ----------------------------------------------------------------------------


@runtime_checkable
class BatchEnv(Protocol):
    """The contract of `oal_engine.BatchEnv` as used from Python."""

    num_episodes: int
    feature_names: Any
    schema_digest: str

    @property
    def done(self) -> np.ndarray: ...

    def reset(self, seeds) -> DecisionBatch: ...

    def step(self, choices) -> DecisionBatch: ...

    def outcomes(self) -> dict[str, np.ndarray]: ...

    def records_json(self, rows=None) -> list[str]: ...

    def snapshot(self, episode: int) -> bytes: ...

    def restore(self, episode: int, blob: bytes) -> None: ...


def native_available() -> bool:
    try:
        import oal_engine
    except ImportError:
        return False
    return hasattr(oal_engine, "BatchEnv")


class NativeEnv:
    """Thin adapter that returns `DecisionBatch` objects from `oal_engine.BatchEnv`."""

    is_mock = False

    def __init__(self, inner: Any):
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        # Optional extensions (observe, last_applied, reseed_future) pass through
        # only when the native module provides them; otherwise AttributeError.
        attr = getattr(self._inner, name)
        if name == "observe":
            return lambda: DecisionBatch.coerce(attr())
        return attr

    @property
    def num_episodes(self) -> int:
        return int(self._inner.num_episodes)

    @property
    def done(self) -> np.ndarray:
        return np.asarray(self._inner.done, bool)

    def reset(self, seeds) -> DecisionBatch:
        return DecisionBatch.coerce(self._inner.reset(np.asarray(seeds, np.uint64)))

    def step(self, choices) -> DecisionBatch:
        return DecisionBatch.coerce(self._inner.step(np.asarray(choices, np.int16)))

    def outcomes(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in dict(self._inner.outcomes()).items()}

    @property
    def feature_names(self) -> Any:
        return self._inner.feature_names

    @property
    def schema_digest(self) -> str:
        return str(self._inner.schema_digest)

    def records_json(self, rows=None) -> list[str]:
        return list(self._inner.records_json(rows))

    def snapshot(self, episode: int) -> bytes:
        return bytes(self._inner.snapshot(episode))

    def restore(self, episode: int, blob: bytes) -> None:
        self._inner.restore(episode, blob)


EnvFactory = Callable[[int], BatchEnv]


def make_env(
    manifest: str | Path | None = None,
    num_episodes: int = 1,
    controlled: str | list[str] = "all",
    workers: int = 0,
    backend: str = "auto",
    mock_config=None,
) -> BatchEnv:
    """Create a batched environment.

    backend="auto" returns the native engine when `oal_engine` is importable and
    otherwise `MockSplitEnv`, with a warning. "native" and "mock" force a choice.
    The mock reads only an optional `[mock]` table from the manifest.
    """
    if backend not in ("auto", "native", "mock"):
        raise ValueError(f"unknown backend {backend!r}")
    if backend == "native" or (backend == "auto" and native_available()):
        if not native_available():
            raise ImportError("oal_engine.BatchEnv is not available; build it with maturin")
        import oal_engine

        if manifest is None:
            raise ValueError("the native engine needs a manifest")
        inner = oal_engine.BatchEnv(
            str(manifest), num_episodes, controlled=controlled, workers=workers
        )
        return NativeEnv(inner)
    from oal.mock_env import MockConfig, MockSplitEnv

    if backend == "auto":
        warnings.warn(
            "oal_engine is not importable; using MockSplitEnv. Mock numbers are not results.",
            stacklevel=2,
        )
    cfg = mock_config if mock_config is not None else MockConfig.from_manifest(manifest)
    return MockSplitEnv(num_episodes, controlled=controlled, workers=workers, config=cfg)


def env_factory(manifest=None, backend="auto", controlled="all", mock_config=None) -> EnvFactory:
    """A factory `f(num_episodes) -> BatchEnv` with the other arguments fixed."""

    def f(num_episodes: int) -> BatchEnv:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return make_env(
                manifest,
                num_episodes,
                controlled=controlled,
                backend=backend,
                mock_config=mock_config,
            )

    return f


def backend_name(env: Any) -> str:
    return "mock" if getattr(env, "is_mock", False) else "native"


MOCK_NOTICE = (
    "Produced on MockSplitEnv, a contract test double. These numbers are not results "
    "and must not be reported as policy performance."
)


def backend_label(env: Any) -> dict[str, str]:
    """Fields to attach to every logged row or printed line: the backend, plus the
    notice on the mock so no copied line looks like a result."""
    name = backend_name(env)
    return {"backend": name, "notice": MOCK_NOTICE} if name == "mock" else {"backend": name}


TRAIN_SEED_BIT = 1 << 63


def derive_seeds(seed: int, wave: int, n: int) -> np.ndarray:
    """Training episode seeds for one wave. The top bit is set so that training
    seeds never collide with evaluation seeds below 2**63."""
    from oal.mock_env import keyed_u64

    return np.array(
        [keyed_u64(0x7472616E, seed, wave, i) | TRAIN_SEED_BIT for i in range(n)], np.uint64
    )


def demo_seeds(indices: Sequence[int]) -> np.ndarray:
    """Episode seeds for ranker demonstrations, by demonstration index.

    Like RL training seeds they carry the top bit, so demonstrations never share
    a seed with the held-out evaluation seeds below 2**63 that every family is
    evaluated on, and they come from their own keyed stream.
    """
    from oal.mock_env import keyed_u64

    return np.array([keyed_u64(0x64656D6F, int(i)) | TRAIN_SEED_BIT for i in indices], np.uint64)


# ----------------------------------------------------------------------------
# Policies at the boundary
# ----------------------------------------------------------------------------


class Policy(Protocol):
    def act(self, batch: DecisionBatch) -> np.ndarray: ...


ActFn = Callable[[DecisionBatch], tuple[np.ndarray, dict[str, np.ndarray]]]


def as_act_fn(policy: Any) -> ActFn:
    """Accept an object with `act_with_info`, `act`, or a plain callable returning choices."""
    if hasattr(policy, "act_with_info"):
        return policy.act_with_info
    fn = policy.act if hasattr(policy, "act") else policy

    def wrapped(batch: DecisionBatch):
        return np.asarray(fn(batch), np.int16), {}

    return wrapped


class AbstainPolicy:
    """Abstain on every row. The engine applies the manifest's rule and logs a fallback."""

    name = "abstain-rule"
    deterministic = True  # each row's choice depends only on that row

    def act(self, batch: DecisionBatch) -> np.ndarray:
        return np.full(len(batch), ABSTAIN, np.int16)


class RandomValidPolicy:
    """Uniform choice among valid menu entries; abstains when none is valid."""

    name = "random-valid"
    deterministic = False

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, batch: DecisionBatch) -> np.ndarray:
        out = np.full(len(batch), ABSTAIN, np.int16)
        for i, v in enumerate(batch.valid):
            idx = np.flatnonzero(v)
            if idx.size:
                out[i] = idx[self.rng.integers(idx.size)]
        return out


# ----------------------------------------------------------------------------
# Rollout collection
# ----------------------------------------------------------------------------


@dataclass
class Transitions:
    """Per-node semi-Markov transitions. Index t is one submitted decision."""

    self_job: np.ndarray
    peers: np.ndarray
    history: np.ndarray
    candidates: np.ndarray
    valid: np.ndarray
    proposed: np.ndarray  # i16, the submitted choice (may be -1)
    applied: np.ndarray  # i16, the choice applied after revalidation
    elapsed_s: np.ndarray  # f64, simulated seconds to the node's next decision or the end
    next_self_job: np.ndarray
    next_peers: np.ndarray
    next_history: np.ndarray
    next_candidates: np.ndarray
    next_valid: np.ndarray
    done: np.ndarray
    reward: np.ndarray  # f32
    episode: np.ndarray  # i64, slot index within the wave
    seed: np.ndarray  # u64
    node: np.ndarray  # u64, asset ID
    seq: np.ndarray  # u64, node-local decision sequence
    chain: np.ndarray  # i64, id of the (episode, node) chain within this collection
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.proposed.shape[0])

    def obs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in OBS_FIELDS}

    def next_obs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, "next_" + k) for k in OBS_FIELDS}


@dataclass
class Rollout:
    transitions: Transitions
    outcomes: list[dict[str, Any]]
    num_transitions: int


def outcome_rows(out: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Split a dict of per-episode arrays into one dict per episode."""
    if not out:
        return []
    n = len(next(iter(out.values())))
    rows = []
    for i in range(n):
        row = {}
        for k, v in out.items():
            x = v[i]
            row[k] = x.item() if isinstance(x, np.generic) else x
        rows.append(row)
    return rows


def collect_episodes(env: BatchEnv, act_fn: ActFn, seeds: Sequence[int]) -> Rollout:
    """Run one episode per slot of `env` to the end and return per-node transitions.

    `act_fn(batch)` returns `(choices i16[B], extras)` where each extras array has
    B rows and is stored per transition (e.g. log-probabilities, values).
    """
    seeds = np.asarray(seeds, np.uint64)
    batch = DecisionBatch.coerce(env.reset(seeds))
    obs_lists: dict[str, list] = {k: [] for k in OBS_FIELDS}
    proposed, applied, times, ep_l, node_l, seq_l = [], [], [], [], [], []
    extras_l: dict[str, list] = {}
    next_idx: list[int] = []  # index of the node's next transition, or -1 at the end
    end_time: dict[int, float] = {}
    returns: dict[int, float] = {}
    open_: dict[tuple[int, int], int] = {}
    ended: list[dict[str, Any]] = []

    def close_finished():
        for row in outcome_rows(env.outcomes()):
            slot = int(row["episode"])
            returns[slot] = float(row["split_share"])
            end_time[slot] = float(row.get("end_time_us", np.nan))
            for key in [k for k in open_ if k[0] == slot]:
                del open_[key]
            ended.append(row)

    close_finished()
    while len(batch) > 0:
        choices, extras = act_fn(batch)
        choices = np.asarray(choices, np.int16)
        if choices.shape != (len(batch),):
            raise ValueError("policy must return one choice per row")
        t_row = (
            batch.time_us.astype(np.float64)
            if batch.time_us is not None
            else np.full(len(batch), np.nan)
        )
        start = len(next_idx)  # global index of this batch's first row
        for i in range(len(batch)):
            key = (int(batch.keys[i, 0]), int(batch.keys[i, 1]))
            t = start + i
            if key in open_:
                next_idx[open_[key]] = t
            open_[key] = t
            next_idx.append(-1)
        for k in OBS_FIELDS:
            obs_lists[k].append(getattr(batch, k))
        proposed.append(choices)
        times.append(t_row)
        ep_l.append(batch.keys[:, 0].astype(np.int64))
        node_l.append(batch.keys[:, 1])
        seq_l.append(batch.keys[:, 2])
        for k, v in extras.items():
            extras_l.setdefault(k, []).append(np.asarray(v))
        batch = DecisionBatch.coerce(env.step(choices))
        app = getattr(env, "last_applied", None)
        applied.append(choices.copy() if app is None else np.asarray(app, np.int16))
        close_finished()
    if not bool(np.all(env.done)):
        raise RuntimeError("environment returned an empty batch before every episode ended")

    if not proposed:
        raise RuntimeError("no decisions were made in this collection")
    obs = {k: np.concatenate(v) for k, v in obs_lists.items()}
    proposed_a = np.concatenate(proposed)
    applied_a = np.concatenate(applied)
    times_a = np.concatenate(times)
    episode_a = np.concatenate(ep_l)
    node_a = np.concatenate(node_l)
    seq_a = np.concatenate(seq_l)
    nxt = np.array(next_idx, np.int64)
    n = len(nxt)
    done = nxt < 0
    reward = np.zeros(n, np.float32)
    elapsed = np.full(n, np.nan)
    for t in range(n):
        slot = int(episode_a[t])
        if done[t]:
            if slot not in returns:
                raise RuntimeError(f"episode slot {slot} ended without an outcome")
            reward[t] = returns[slot]
            elapsed[t] = (end_time.get(slot, np.nan) - times_a[t]) / 1e6
        else:
            elapsed[t] = (times_a[nxt[t]] - times_a[t]) / 1e6
    safe = np.where(done, 0, nxt)
    next_obs = {k: v[safe].copy() for k, v in obs.items()}
    for k, v in next_obs.items():
        v[done] = 0
    chain_keys = {}
    chain = np.array(
        [
            chain_keys.setdefault((int(e), int(nd)), len(chain_keys))
            for e, nd in zip(episode_a, node_a)
        ],
        np.int64,
    )
    seed_a = seeds[episode_a]
    tr = Transitions(
        **obs,
        proposed=proposed_a,
        applied=applied_a,
        elapsed_s=elapsed,
        **{"next_" + k: v for k, v in next_obs.items()},
        done=done,
        reward=reward,
        episode=episode_a,
        seed=seed_a,
        node=node_a,
        seq=seq_a,
        chain=chain,
        extras={k: np.concatenate(v) for k, v in extras_l.items()},
    )
    ended.sort(key=lambda r: int(r["episode"]))
    return Rollout(tr, ended, n)


def returns_to_go(tr: Transitions, gamma: float = 1.0) -> np.ndarray:
    """Per-chain discounted sum of future rewards. With gamma = 1 every transition
    of a node in an episode receives that episode's return R."""
    g = np.zeros(len(tr), np.float64)
    acc: dict[int, float] = {}
    for t in range(len(tr) - 1, -1, -1):
        c = int(tr.chain[t])
        acc[c] = float(tr.reward[t]) + gamma * acc.get(c, 0.0)
        g[t] = acc[c]
    return g


def nstep_targets(tr: Transitions, n: int, gamma: float = 1.0, extend_past_no_choice: bool = True):
    """n-step returns along each node's chain.

    Returns (G, boot_index, boot_discount). G sums rewards of transitions t..t+n-1
    in the chain. boot_index is the transition whose next observation bootstraps
    the target, or -1 when the chain ends within n steps.

    With `extend_past_no_choice`, a bootstrap observation with no valid slot (the
    engine applies its rule there, so it has no action value to maximize) is
    skipped: the window extends through it, adding its rewards, to the next
    observation of the chain that offers a choice, or to the end of the chain.
    """
    by_chain: dict[int, list[int]] = {}
    for t in range(len(tr)):
        by_chain.setdefault(int(tr.chain[t]), []).append(t)
    g = np.zeros(len(tr), np.float64)
    boot = np.full(len(tr), -1, np.int64)
    disc = np.zeros(len(tr), np.float64)
    for idxs in by_chain.values():
        m = len(idxs)
        for j, t in enumerate(idxs):
            last = min(j + n, m) - 1
            if extend_past_no_choice:
                while last < m - 1 and not tr.next_valid[idxs[last]].any():
                    last += 1
            g[t] = sum(gamma**i * float(tr.reward[idxs[j + i]]) for i in range(last - j + 1))
            if not tr.done[idxs[last]]:
                boot[t] = idxs[last]
                disc[t] = gamma ** (last - j + 1)
    return g, boot, disc
