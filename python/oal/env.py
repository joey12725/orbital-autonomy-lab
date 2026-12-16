"""The Python side of the decision boundary.

This module fixes how learners talk to `oal_engine.BatchEnv` (crates/README.md,
"Tensor layout" and "Python environment"):

- `DecisionBatch`: one row per pending decision, with the six layout arrays.
- `BatchEnv`: the Protocol both the native module and `MockSplitEnv` satisfy.
- `obs_shapes`: the per-row block shapes an environment exposes as `env.shapes`.
  Learners size themselves from these, never from fixed widths, so a wider
  layout in the engine needs no edit here. The native shapes, column names and
  schema digest all come from the Rust contract (`oal_contract::tensor`);
  `native_layout()` returns its layout document
  (crates/oal-contract/fixtures/layout.json).
- `make_env`: the native environment when `oal_engine` imports, otherwise the mock.
- `rule_outcomes`: episodes decided entirely by one of the engine's rule policies.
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

import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

# The layout the native engine speaks. Only the name is fixed here; every width,
# column name and the schema digest come from the engine (`env.shapes`,
# `env.feature_names`, `env.schema_digest`, `native_layout()`), and the native
# contract tests check this name against `oal_engine.OBS_SCHEMA`.
OBS_SCHEMA = "oal.obs/2"
ABSTAIN = -1

# Block names in layout order and their dtypes. Shapes are not fixed here: every
# environment exposes `env.shapes` (block -> shape of one row, without the batch
# axis), and learners size themselves from it, so a wider layout needs no edit.
BLOCKS = ("keys", "self_job", "peers", "history", "candidates", "valid")
OBS_FIELDS = ("self_job", "peers", "history", "candidates", "valid")
OBS_DTYPES = {
    "keys": np.uint64,
    "self_job": np.float32,
    "peers": np.float32,
    "history": np.float32,
    "candidates": np.float32,
    "valid": np.bool_,
}
# Routing columns of `keys`, never model input: episode slot, node asset ID,
# node-local decision sequence. Code here indexes them by position.
KEY_COLUMNS = ("episode", "node", "seq")
KEY_WIDTH = len(KEY_COLUMNS)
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

Shapes = dict[str, tuple[int, ...]]


def obs_shapes(source: Any) -> Shapes:
    """The per-row block shapes of an environment (its `shapes` attribute) or of a
    shapes mapping, checked for the structure every layout fixes: `keys` has the
    routing columns, `peers`, `history` and `candidates` are two-dimensional, and
    `valid` has one flag per candidate row. Widths are whatever the source says."""
    raw = getattr(source, "shapes", source)
    if raw is None:
        raise ValueError("the environment exposes no `shapes`")
    shapes = {k: tuple(int(x) for x in raw[k]) for k in BLOCKS}
    if shapes["keys"] != (KEY_WIDTH,):
        raise ValueError(f"keys must have shape ({KEY_WIDTH},), got {shapes['keys']}")
    for k in ("peers", "history", "candidates"):
        if len(shapes[k]) != 2:
            raise ValueError(f"{k} must be two-dimensional per row, got {shapes[k]}")
    if len(shapes["self_job"]) != 1:
        raise ValueError(f"self_job must be one-dimensional per row, got {shapes['self_job']}")
    if shapes["valid"] != shapes["candidates"][:1]:
        raise ValueError("valid must have one flag per candidate row")
    return shapes


def context_dim(shapes: Shapes, history_out: int | None = None) -> int:
    """Width of [self_job, flattened peers, history encoding]; the history encoding
    is the flattened window unless `history_out` gives an encoder width."""
    s = obs_shapes(shapes)
    hist = history_out if history_out is not None else int(np.prod(s["history"]))
    return int(np.prod(s["self_job"])) + int(np.prod(s["peers"])) + hist


def candidate_dim(shapes: Shapes) -> int:
    """Features per menu entry."""
    return obs_shapes(shapes)["candidates"][1]


def menu_size(shapes: Shapes) -> int:
    """Menu entries per row."""
    return obs_shapes(shapes)["candidates"][0]


def flat_feature_names(names: Any) -> list[str]:
    """`array.column` names in layout order, from either form an environment may
    give: a mapping of block -> column list, or the flat list itself."""
    if names is None:
        return []
    if isinstance(names, dict):
        return [f"{block}.{col}" for block, cols in names.items() for col in cols]
    return [str(n) for n in names]


# ----------------------------------------------------------------------------
# The contract's layout document
# ----------------------------------------------------------------------------

# The committed layout document (`oal_contract::tensor::layout_json`), kept current by
# crates/oal-contract/tests/fixtures.rs. Its `blocks` list gives each block's name,
# dtype, per-row shape and ordered columns with a meaning and a scale.
LAYOUT_FIXTURE = (
    Path(__file__).resolve().parents[2] / "crates" / "oal-contract" / "fixtures" / "layout.json"
)
# Blocks whose columns are model features (`env.feature_names` keys), in layout order.
FEATURE_BLOCKS = ("self_job", "peers", "history", "candidates")


def contract_layout(path: str | Path | None = None) -> dict[str, Any]:
    """The tensor layout document: `path`, else the committed fixture
    crates/oal-contract/fixtures/layout.json, else (when the package runs outside a
    checkout) the native module's own copy."""
    p = Path(path) if path is not None else LAYOUT_FIXTURE
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if path is None and native_available():
        return native_layout()
    raise FileNotFoundError(f"no layout document at {p} and no native module to ask")


def layout_shapes(layout: dict[str, Any]) -> Shapes:
    """`env.shapes` of a layout document: block name to the shape of one row."""
    shapes = {b["name"]: tuple(int(x) for x in b["shape"]) for b in layout["blocks"]}
    shapes.setdefault("valid", shapes["candidates"][:1])
    return obs_shapes(shapes)


def layout_feature_names(layout: dict[str, Any]) -> dict[str, list[str]]:
    """`env.feature_names` of a layout document: feature block to its column names, in
    layout order (the form the native module gives)."""
    cols = {b["name"]: [c["name"] for c in b["columns"]] for b in layout["blocks"]}
    return {k: list(cols[k]) for k in FEATURE_BLOCKS}


def column_scale(scale: str) -> Callable[[Any], float]:
    """The encoder of one column from its declared scale (crates/README.md, "Tensor
    layout"): a flag is 0 or 1; a signed quantity `x` is `x/(|x|+k)`; a count or size `n`
    is `n/(n+k)`; parts per million are clamped to [0, 1]; an alias `a` is `(a+1)/m`, 0
    for none. `None` encodes as 0, which every scale reads as absent."""
    import re

    s = scale.strip()
    if s == "0 or 1":
        return lambda v: 1.0 if v else 0.0
    if s == "raw":
        return lambda v: 0.0 if v is None else float(v)
    m = re.fullmatch(r"x/\(\|x\|\+k\), x in \S+, k = (\d+) \S+", s)
    if m:
        k = float(m.group(1))
        return lambda v: 0.0 if v is None else float(v) / (abs(float(v)) + k)
    m = re.fullmatch(r"n/\(n\+k\), n in .+, k = (\d+) .+", s)
    if m:
        k = float(m.group(1))
        return lambda v: 0.0 if v is None else max(float(v), 0.0) / (max(float(v), 0.0) + k)
    m = re.fullmatch(r"ppm/1e6, clamped to \[0, 1\]", s)
    if m:
        return lambda v: 0.0 if v is None else min(max(float(v) / 1e6, 0.0), 1.0)
    m = re.fullmatch(r"\(alias\+1\)/(\d+); 0 when absent", s)
    if m:
        d = float(m.group(1))
        return lambda v: 0.0 if v is None else (float(v) + 1.0) / d
    raise ValueError(f"unknown column scale {scale!r}")


class LayoutEncoder:
    """Encodes named raw values into one block row of a layout document. Columns not
    given stay 0. Unknown names raise, so an encoder cannot write a column the layout
    does not have."""

    def __init__(self, layout: dict[str, Any]):
        self._cols: dict[str, dict[str, tuple[int, Callable[[Any], float]]]] = {}
        for b in layout["blocks"]:
            if b["name"] in FEATURE_BLOCKS:
                self._cols[b["name"]] = {
                    c["name"]: (i, column_scale(c["scale"])) for i, c in enumerate(b["columns"])
                }

    def width(self, block: str) -> int:
        return len(self._cols[block])

    def row(self, block: str, values: dict[str, Any]) -> np.ndarray:
        cols = self._cols[block]
        out = np.zeros(len(cols), np.float32)
        for name, v in values.items():
            if name not in cols:
                raise KeyError(f"{block} has no column {name!r}")
            i, enc = cols[name]
            out[i] = enc(v)
        return out


# ----------------------------------------------------------------------------
# Batches
# ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class DecisionBatch:
    """Rows of pending decisions in the environment's layout, sorted by episode, time, node,
    sequence.

    `time_us` is an extension: the node-local observation time of each row in
    microseconds (harness metadata, not a model input), or None when the backend
    does not expose it.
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
    def empty(cls, shapes: Shapes) -> DecisionBatch:
        s = obs_shapes(shapes)
        arrays = {k: np.zeros((0, *s[k]), OBS_DTYPES[k]) for k in BLOCKS}
        return cls(**arrays, time_us=np.zeros(0, np.int64))

    @classmethod
    def coerce(cls, obj: Any) -> DecisionBatch:
        """Wrap any object exposing the six arrays as attributes (e.g. a native batch)."""
        if isinstance(obj, DecisionBatch):
            return obj
        if type(obj).__module__ == "oal_engine":
            return cls(
                keys=obj.keys,
                self_job=obj.self_job,
                peers=obj.peers,
                history=obj.history,
                candidates=obj.candidates,
                valid=obj.valid,
                time_us=obj.time_us,
            )
        arrays = {}
        for name in BLOCKS:
            arrays[name] = np.ascontiguousarray(
                np.asarray(getattr(obj, name)), dtype=OBS_DTYPES[name]
            )
        t = getattr(obj, "time_us", None)
        return cls(**arrays, time_us=None if t is None else np.asarray(t, np.int64))

    def select(self, idx) -> DecisionBatch:
        return DecisionBatch(
            **{k: getattr(self, k)[idx] for k in BLOCKS},
            time_us=None if self.time_us is None else self.time_us[idx],
        )

    def obs(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in OBS_FIELDS}

    def shapes(self) -> Shapes:
        """The per-row shapes this batch carries."""
        return {k: tuple(getattr(self, k).shape[1:]) for k in BLOCKS}

    def validate(self, shapes: Shapes | None = None) -> None:
        """Check shapes, dtypes and finiteness against the layout structure, and
        against `shapes` (usually `env.shapes`) when given. Raise ValueError."""
        b = len(self)
        expected = obs_shapes(self.shapes() if shapes is None else shapes)
        for name in BLOCKS:
            arr = getattr(self, name)
            dt = OBS_DTYPES[name]
            if arr.shape != (b, *expected[name]):
                raise ValueError(f"{name}: shape {arr.shape}, expected {(b, *expected[name])}")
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
    shapes: Any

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
        # Optional extensions (observe, last_applied, reseed_future, reset_episodes,
        # rule_choices, ...) pass through only when the native module provides
        # them; otherwise AttributeError.
        if name.startswith("_"):
            raise AttributeError(name)
        attr = getattr(self._inner, name)
        if name == "observe":
            return lambda: DecisionBatch.coerce(attr())
        if name == "reset_episodes":
            return lambda indices, seeds: DecisionBatch.coerce(
                attr(np.asarray(indices, np.int64), np.asarray(seeds, np.uint64))
            )
        if name == "last_applied":
            return np.asarray(attr, np.int16)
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
    def shapes(self) -> Shapes:
        return obs_shapes(self._inner)

    @property
    def schema_digest(self) -> str:
        return str(self._inner.schema_digest)

    @property
    def layout(self) -> dict[str, Any]:
        """The engine's tensor layout document (see `native_layout`)."""
        return json.loads(self._inner.layout_json)

    def records_json(self, rows=None) -> list[str]:
        return list(self._inner.records_json(rows))

    def snapshot(self, episode: int) -> bytes:
        return bytes(self._inner.snapshot(episode))

    def restore(self, episode: int, blob: bytes) -> None:
        self._inner.restore(episode, bytes(blob))


EnvFactory = Callable[[int], BatchEnv]


def make_env(
    manifest: str | Path | None = None,
    num_episodes: int = 1,
    controlled: str | list[str] = "all",
    workers: int = 0,
    backend: str = "auto",
    mock_config=None,
    overrides: dict[str, Any] | None = None,
) -> BatchEnv:
    """Create a batched environment.

    backend="auto" returns the native engine when `oal_engine` is importable and
    otherwise `MockSplitEnv`, with a warning. "native" and "mock" force a choice.
    The mock reads only an optional `[mock]` table from the manifest. `overrides`
    maps dotted manifest keys to values (for example
    `{"scenario.params.return_window_s": 12}`) and applies to the native engine only.
    """
    if backend not in ("auto", "native", "mock"):
        raise ValueError(f"unknown backend {backend!r}")
    if backend == "native" or (backend == "auto" and native_available()):
        if not native_available():
            raise ImportError("oal_engine.BatchEnv is not available; build it with maturin")
        import oal_engine

        if manifest is None:
            raise ValueError("the native engine needs a manifest")
        kwargs: dict[str, Any] = {"controlled": controlled, "workers": workers}
        if overrides:
            kwargs["overrides"] = dict(overrides)
        source = manifest if type(manifest).__module__ == "oal_engine" else str(manifest)
        inner = oal_engine.BatchEnv(source, num_episodes, **kwargs)
        return NativeEnv(inner)
    from oal.mock_env import MockConfig, MockSplitEnv

    if overrides:
        raise ValueError("manifest overrides apply to the native engine only")
    if backend == "auto":
        warnings.warn(
            "oal_engine is not importable; using MockSplitEnv. Mock numbers are not results.",
            stacklevel=2,
        )
    cfg = mock_config if mock_config is not None else MockConfig.from_manifest(manifest)
    return MockSplitEnv(num_episodes, controlled=controlled, workers=workers, config=cfg)


def env_factory(
    manifest=None,
    backend="auto",
    controlled="all",
    mock_config=None,
    workers: int = 0,
    overrides: dict[str, Any] | None = None,
) -> EnvFactory:
    """A factory `f(num_episodes) -> BatchEnv` with the other arguments fixed."""

    def f(num_episodes: int) -> BatchEnv:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return make_env(
                manifest,
                num_episodes,
                controlled=controlled,
                workers=workers,
                backend=backend,
                mock_config=mock_config,
                overrides=overrides,
            )

    return f


def native_layout() -> dict[str, Any]:
    """The native engine's tensor layout document: schema, schema digest, value
    range, and for each block its dtype, per-row shape and ordered columns with
    meaning and scale. The same JSON as crates/oal-contract/fixtures/layout.json."""
    import oal_engine

    return json.loads(oal_engine.layout_json())


def rule_policies() -> tuple[str, ...]:
    """Rule policies the native engine can run for uncontrolled nodes."""
    import oal_engine

    return tuple(oal_engine.rule_policies())


def rule_outcomes(
    manifest: str | Path,
    policy: str,
    seeds: Sequence[int],
    overrides: dict[str, Any] | None = None,
    workers: int = 0,
) -> list[dict[str, Any]]:
    """Run episodes in which every node is decided inside the engine by the rule
    `policy` (no node is controlled from Python) and return one outcome row per
    seed, in the order of `seeds`, shaped like `oal.train.evaluate.evaluate` rows
    so rules pair seed by seed with learned policies."""
    seeds = [int(s) for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    env = make_env(
        manifest,
        len(seeds),
        controlled=[],
        workers=workers,
        backend="native",
        overrides={**(overrides or {}), "policy.default": policy},
    )
    batch = env.reset(np.array(seeds, np.uint64))
    if len(batch):
        raise RuntimeError("a rule-only environment exposed decision rows")
    rows = {int(r["episode"]): r for r in outcome_rows(env.outcomes())}
    out = []
    for slot, seed in enumerate(seeds):
        row = {k: v for k, v in rows[slot].items() if k not in ("episode", "decision_outcomes")}
        row.update(seed=seed, policy=policy, transitions=0, policy_fallbacks=0)
        out.append(row)
    return out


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


def collect_episodes(
    env: BatchEnv, act_fn: ActFn, seeds: Sequence[int], *, include_next_obs: bool = True
) -> Rollout:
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

    if bool(np.any(env.done)):
        close_finished()
    while len(batch) > 0:
        b_len = len(batch)
        choices, extras = act_fn(batch)
        choices = np.asarray(choices, np.int16)
        if choices.shape != (b_len,):
            raise ValueError("policy must return one choice per row")
        t_row = (
            batch.time_us.astype(np.float64)
            if batch.time_us is not None
            else np.full(b_len, np.nan)
        )
        start = len(next_idx)  # global index of this batch's first row
        next_idx.extend([-1] * b_len)
        k_ep = batch.keys[:, 0].tolist()
        k_nd = batch.keys[:, 1].tolist()
        for i in range(b_len):
            key = (k_ep[i], k_nd[i])
            t = start + i
            prev = open_.get(key)
            if prev is not None:
                next_idx[prev] = t
            open_[key] = t
        obs_lists["self_job"].append(batch.self_job)
        obs_lists["peers"].append(batch.peers)
        obs_lists["history"].append(batch.history)
        obs_lists["candidates"].append(batch.candidates)
        obs_lists["valid"].append(batch.valid)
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
        if int(np.count_nonzero(env.done)) > len(returns):
            close_finished()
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
    num_ep = len(seeds)
    missing_slots = set(episode_a[done].tolist()) - set(returns)
    if missing_slots:
        raise RuntimeError(f"episode slot {min(missing_slots)} ended without an outcome")
    ret_arr = np.zeros(num_ep, np.float32)
    end_arr = np.full(num_ep, np.nan, np.float64)
    for slot, r_val in returns.items():
        ret_arr[slot] = r_val
        end_arr[slot] = end_time.get(slot, np.nan)
    reward[done] = ret_arr[episode_a[done]]
    safe = np.where(done, 0, nxt)
    elapsed = np.where(done, (end_arr[episode_a] - times_a) / 1e6, (times_a[safe] - times_a) / 1e6)
    if include_next_obs:
        next_obs = {k: v[safe].copy() for k, v in obs.items()}
        for v in next_obs.values():
            v[done] = 0
    else:
        next_obs = {k: np.zeros((0, *v.shape[1:]), v.dtype) for k, v in obs.items()}
    chain_keys: dict[tuple[int, int], int] = {}
    chain = np.array(
        [
            chain_keys.setdefault(pair, len(chain_keys))
            for pair in zip(episode_a.tolist(), node_a.tolist())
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
    total = len(tr)
    by_chain: dict[int, list[int]] = {}
    for t, c in enumerate(tr.chain.tolist()):
        by_chain.setdefault(c, []).append(t)
    g = np.zeros(total, np.float64)
    boot = np.full(total, -1, np.int64)
    disc = np.zeros(total, np.float64)
    has_choice = tr.next_valid.any(axis=1).tolist() if extend_past_no_choice else None
    done_l = tr.done.tolist()
    rew_l = tr.reward.tolist()
    unit_gamma = gamma == 1.0
    for idxs in by_chain.values():
        m = len(idxs)
        for j, t in enumerate(idxs):
            last = min(j + n, m) - 1
            if has_choice is not None:
                while last < m - 1 and not has_choice[idxs[last]]:
                    last += 1
            if unit_gamma:
                s = 0.0
                for k in range(j, last + 1):
                    s += rew_l[idxs[k]]
                g[t] = s
                if not done_l[idxs[last]]:
                    boot[t] = idxs[last]
                    disc[t] = 1.0
            else:
                g[t] = sum(gamma**i * float(rew_l[idxs[j + i]]) for i in range(last - j + 1))
                if not done_l[idxs[last]]:
                    boot[t] = idxs[last]
                    disc[t] = gamma ** (last - j + 1)
    return g, boot, disc
