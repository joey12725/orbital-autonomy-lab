"""The training and evaluation distribution of Experiment D: randomized split parents.

Protocol OAL-CPU-01, section 5: the RL pilots train on "the same equal-weight mixture of
randomized A1-A3 primary split conditions used in Experiment A", with families, gaps and
parent disturbances drawn independently of policy actions.

- `PRIMARY_CONDITIONS` are the nine ample-return stressed conditions of Experiment A: families
  `prereg_a1`..`prereg_a3` (scenarios/families/prereg-a/) crossed with 2, 10 and 30 minute
  cuts. Experiment A weights each 1/9.
- `condition_of(seed)` assigns a condition to a parent seed by a keyed draw that depends on
  the seed alone, never on a policy, so every policy meets the same condition on a parent.
- `ManifestSource` turns (family, regime, parent seed) into the generated manifest through
  `oal episode`, the same generator `oal sweep` uses, with an optional disk cache keyed by the
  binary's hash and background prefetching.
- `MixtureEnv` presents one single-slot native `oal_engine.BatchEnv` per parent as one batched
  environment with the `oal.env.BatchEnv` contract (rows sorted by slot, `keys[:, 0]` the slot,
  `last_applied`, outcomes only after an episode ends). Each parent's engine is seeded with the
  parent seed, exactly as `oal sweep` runs it, so a rule policy reproduces the sweep's digest.

Nothing here reads an outcome before its episode ends; the condition labels added to each
outcome row are scenario metadata chosen before the episode starts.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from oal.env import BLOCKS, OBS_DTYPES, DecisionBatch, obs_shapes

REPO = Path(__file__).resolve().parents[3]
FAMILIES_DIR = REPO / "scenarios" / "families" / "prereg-a"
CUT_MINUTES = (2, 10, 30)
PRIMARY_CONDITIONS: tuple[tuple[str, str], ...] = tuple(
    (f"prereg_a{k}", f"c{m:02d}_ample") for k in (1, 2, 3) for m in CUT_MINUTES
)
# The island workers of every prereg-a parent: the learner decides for these roles only.
ISLAND = ("D", "E", "F")
# Key of the condition draw ("DRLC"). Changing it changes every parent's condition.
CONDITION_TAG = 0x4452_4C43


def condition_of(seed: int, conditions: Sequence[tuple[str, str]] = PRIMARY_CONDITIONS) -> int:
    """Index of the condition a parent seed is assigned, by a keyed draw on the seed alone.
    Each condition has probability 1/len(conditions) up to a bias below 1e-18."""
    from oal.mock_env import keyed_u64

    return int(keyed_u64(CONDITION_TAG, int(seed)) % len(conditions))


def condition_label(family: str, regime: str) -> str:
    return f"{family}/{regime}"


def find_oal_bin() -> Path | None:
    """The `oal` binary: $OAL_BIN, else $CARGO_TARGET_DIR/release/oal, else target/release/oal
    of this checkout. None when none exists."""
    cands = []
    if os.environ.get("OAL_BIN"):
        cands.append(Path(os.environ["OAL_BIN"]))
    if os.environ.get("CARGO_TARGET_DIR"):
        cands.append(Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "oal")
    cands.append(REPO / "target" / "release" / "oal")
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ManifestSource:
    """Generated manifests for (family, regime, parent seed), from `oal episode`.

    `workers` background threads generate ahead of use (`prefetch`); each runs one `oal`
    subprocess at a time. With `cache_dir`, manifests are also kept on disk under a directory
    named by the binary's and the families' hashes, so a manifest from another build is never
    reused. `wait_s` accumulates the time callers spent blocked on generation.
    """

    def __init__(
        self,
        oal_bin: str | Path | None = None,
        families_dir: str | Path = FAMILIES_DIR,
        workers: int = 1,
        cache_dir: str | Path | None = None,
    ):
        b = Path(oal_bin) if oal_bin is not None else find_oal_bin()
        if b is None or not b.is_file():
            raise FileNotFoundError(
                "the `oal` binary is needed to generate split parents: build it with "
                "`cargo build --release -p oal-cli` or set OAL_BIN"
            )
        self.oal_bin = b
        self.families_dir = Path(families_dir)
        self.binary_sha256 = file_sha256(b)
        fam = hashlib.sha256()
        for p in sorted(self.families_dir.glob("*.toml")):
            fam.update(p.name.encode() + b"\0" + p.read_bytes())
        self.families_sha256 = fam.hexdigest()
        self.cache_dir = None
        if cache_dir is not None:
            self.cache_dir = (
                Path(cache_dir) / f"{self.binary_sha256[:16]}-{self.families_sha256[:16]}"
            )
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self._futures: dict[tuple[str, str, int], Future] = {}
        self.wait_s = 0.0
        self.generated = 0

    def _path(self, key: tuple[str, str, int]) -> Path | None:
        if self.cache_dir is None:
            return None
        f, r, s = key
        return self.cache_dir / f"{f}__{r}__{s}.toml"

    def _load(self, key: tuple[str, str, int]) -> str:
        p = self._path(key)
        if p is not None and p.is_file():
            return p.read_text()
        f, r, s = key
        res = subprocess.run(
            [
                str(self.oal_bin),
                "episode",
                "--families",
                str(self.families_dir),
                "--family",
                f,
                "--regime",
                r,
                "--seed",
                str(int(s)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"oal episode {f}/{r}/{s} failed: {res.stderr.strip()}")
        self.generated += 1
        if p is not None:
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(res.stdout)
            tmp.replace(p)
        return res.stdout

    def prefetch(self, keys: Sequence[tuple[str, str, int]]) -> None:
        for k in keys:
            k = (str(k[0]), str(k[1]), int(k[2]))
            if k not in self._futures:
                self._futures[k] = self._pool.submit(self._load, k)

    def get(self, key: tuple[str, str, int]) -> str:
        key = (str(key[0]), str(key[1]), int(key[2]))
        t0 = time.perf_counter()
        fut = self._futures.pop(key, None)
        text = fut.result() if fut is not None else self._load(key)
        self.wait_s += time.perf_counter() - t0
        return text

    def get_many(self, keys: Sequence[tuple[str, str, int]]) -> list[str]:
        self.prefetch(keys)
        return [self.get(k) for k in keys]

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class MixtureEnv:
    """Batched episodes of different generated parents, one native engine per slot.

    `controlled` lists the roles whose decisions are exposed: by default the three island
    workers D, E and F (`ISLAND`). Every other deciding node (the connected side A-C, the
    relay) is answered inside Rust by `rule` (the manifest's default when None) through the
    same submit path. `controlled=[]` runs every episode wholly inside Rust, so `reset`
    returns an empty batch with every outcome ready. Slot i's episode is the parent
    `seeds[i]` under its keyed condition (`assign`). Each engine is seeded with the parent seed.
    """

    is_mock = False

    def __init__(
        self,
        num_episodes: int,
        source: ManifestSource,
        controlled: str | list[str] | tuple[str, ...] = ("D", "E", "F"),
        rule: str | None = None,
        conditions: Sequence[tuple[str, str]] = PRIMARY_CONDITIONS,
        step_workers: int = 1,
    ):
        import oal_engine

        if num_episodes < 1:
            raise ValueError("num_episodes must be positive")
        self._mod = oal_engine
        self.num_episodes = int(num_episodes)
        self.source = source
        self.controlled = controlled
        self.rule = rule
        self.conditions = tuple(conditions)
        self._envs: list[Any] = [None] * self.num_episodes
        self._rows = np.zeros(self.num_episodes, np.int64)
        self._seeds = np.zeros(self.num_episodes, np.uint64)
        self._labels: list[tuple[str, str]] = [("", "")] * self.num_episodes
        # Asset IDs of the roles in each slot's parent, from the generator's header.
        self.role_assets: list[dict[str, int]] = [{} for _ in range(self.num_episodes)]
        self._reported = np.zeros(self.num_episodes, bool)
        self._last_applied = np.zeros(0, np.int16)
        self._step_pool = (
            ThreadPoolExecutor(max_workers=int(step_workers)) if step_workers > 1 else None
        )
        self.shapes = obs_shapes(oal_engine.shapes())
        self.feature_names = oal_engine.feature_names()
        self.schema_digest = str(oal_engine.schema_digest())
        # Wall seconds by part, for the calibration's time split.
        self.timing = {"generate_wait": 0.0, "construct": 0.0, "engine": 0.0}

    # -- the parent of a slot -------------------------------------------------

    def spec_of(self, seed: int) -> tuple[str, str]:
        return self.conditions[condition_of(seed, self.conditions)]

    def prefetch(self, seeds: Sequence[int]) -> None:
        self.source.prefetch([(*self.spec_of(int(s)), int(s)) for s in seeds])

    # -- the BatchEnv contract -----------------------------------------------

    @property
    def done(self) -> np.ndarray:
        return np.array([e is None or bool(np.asarray(e.done).all()) for e in self._envs], bool)

    @property
    def last_applied(self) -> np.ndarray:
        return self._last_applied.copy()

    def _make(self, text: str):
        overrides = {"policy.default": self.rule} if self.rule else None
        controlled = self.controlled if isinstance(self.controlled, str) else list(self.controlled)
        kwargs: dict[str, Any] = {"controlled": controlled, "workers": 1}
        if overrides:
            kwargs["overrides"] = overrides
        return self._mod.BatchEnv(text, 1, **kwargs)

    def reset(self, seeds) -> DecisionBatch:
        seeds = np.asarray(seeds, np.uint64)
        if seeds.shape != (self.num_episodes,):
            raise ValueError(f"reset needs {self.num_episodes} seeds, got {seeds.shape}")
        if len(set(seeds.tolist())) != len(seeds):
            raise ValueError("seeds of one batch must be distinct")
        specs = [self.spec_of(int(s)) for s in seeds]
        keys = [(f, r, int(s)) for (f, r), s in zip(specs, seeds)]
        w0 = self.source.wait_s
        texts = self.source.get_many(keys)
        self.timing["generate_wait"] += self.source.wait_s - w0
        batches = []
        for i, (text, s) in enumerate(zip(texts, seeds)):
            t0 = time.perf_counter()
            env = self._make(text)
            self.timing["construct"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            b = env.reset(np.array([s], np.uint64))
            self.timing["engine"] += time.perf_counter() - t0
            self._envs[i] = env
            batches.append(b)
        self._seeds = seeds.copy()
        self._labels = specs
        self.role_assets = [manifest_roles(t).get("assets", {}) for t in texts]
        self._reported[:] = False
        self._last_applied = np.zeros(0, np.int16)
        return self._concat(batches)

    def step(self, choices) -> DecisionBatch:
        choices = np.asarray(choices, np.int16)
        if choices.shape != (int(self._rows.sum()),):
            raise ValueError(f"step needs {int(self._rows.sum())} choices, got {choices.shape[0]}")
        starts = np.concatenate([[0], np.cumsum(self._rows)])
        active = [i for i in range(self.num_episodes) if self._rows[i] > 0]
        # Validate every slot's choices before any engine advances, as the native env does.
        for i in active:
            c = choices[starts[i] : starts[i + 1]].astype(np.int64)
            valid = self._valid[starts[i] : starts[i + 1]]
            bad = (c < -1) | (c >= valid.shape[1])
            pick = np.flatnonzero((c >= 0) & ~bad)
            bad[pick] |= ~valid[pick, c[pick]]
            if bad.any():
                raise ValueError(f"invalid choice for slot {i}: {c[bad].tolist()}")

        def run(i):
            return self._envs[i].step(choices[starts[i] : starts[i + 1]])

        t0 = time.perf_counter()
        if self._step_pool is not None and len(active) > 1:
            stepped = dict(zip(active, self._step_pool.map(run, active)))
        else:
            stepped = {i: run(i) for i in active}
        self.timing["engine"] += time.perf_counter() - t0
        self._last_applied = (
            np.concatenate([np.asarray(self._envs[i].last_applied, np.int16) for i in active])
            if active
            else np.zeros(0, np.int16)
        )
        batches = [
            stepped[i] if i in stepped else _EmptyRows(self.shapes)
            for i in range(self.num_episodes)
        ]
        return self._concat(batches)

    def _concat(self, batches) -> DecisionBatch:
        parts = []
        for i, b in enumerate(batches):
            d = DecisionBatch.coerce(b)
            self._rows[i] = len(d)
            if len(d):
                keys = d.keys.copy()
                keys[:, 0] = i
                d = DecisionBatch(
                    keys=keys,
                    self_job=d.self_job,
                    peers=d.peers,
                    history=d.history,
                    candidates=d.candidates,
                    valid=d.valid,
                    time_us=d.time_us,
                )
                parts.append(d)
        if not parts:
            out = DecisionBatch.empty(self.shapes)
        else:
            out = DecisionBatch(
                **{k: np.concatenate([getattr(p, k) for p in parts]) for k in BLOCKS},
                time_us=np.concatenate([p.time_us for p in parts]),
            )
        self._valid = out.valid
        return out

    def outcomes(self) -> dict[str, Any]:
        """Rows for episodes that ended since the last call, with the slot as `episode` and
        the parent's condition (`family`, `regime`, `condition`) attached."""
        rows: list[dict[str, Any]] = []
        for i, env in enumerate(self._envs):
            if env is None or self._reported[i] or not bool(np.asarray(env.done).all()):
                continue
            out = dict(env.outcomes())
            if not out or len(out["episode"]) == 0:
                continue
            self._reported[i] = True
            row = {k: v[0] for k, v in out.items()}
            row["episode"] = i
            row["seed"] = int(self._seeds[i])
            f, r = self._labels[i]
            row["family"], row["regime"] = f, r
            row["condition"] = condition_label(f, r)
            rows.append(row)
        if not rows:
            return {}
        return {k: [r[k] for r in rows] for k in rows[0]}

    def rule_choices(self, name: str | None = None) -> np.ndarray:
        """What a rule policy chooses on each row of the current batch."""
        parts = [
            np.asarray(self._envs[i].rule_choices(name), np.int16)
            for i in range(self.num_episodes)
            if self._rows[i] > 0
        ]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

    def records_json(self, rows=None) -> list[str]:
        out: list[str] = []
        for i in range(self.num_episodes):
            if self._rows[i] > 0:
                out.extend(self._envs[i].records_json(None))
        return out if rows is None else [out[int(r)] for r in rows]

    def close(self) -> None:
        if self._step_pool is not None:
            self._step_pool.shutdown(wait=False)


class _EmptyRows:
    """Zero rows in the layout, for a slot that has ended."""

    def __init__(self, shapes):
        for k in BLOCKS:
            setattr(self, k, np.zeros((0, *shapes[k]), OBS_DTYPES[k]))
        self.time_us = np.zeros(0, np.int64)


def manifest_roles(text: str) -> dict[str, Any]:
    """The role summary `oal episode` writes in its header (`# roles: {...}`), or {}."""
    import json

    for line in text.splitlines()[:4]:
        if line.startswith("# roles: "):
            return json.loads(line[len("# roles: ") :])
    return {}


def mixture_factory(source: ManifestSource, controlled=ISLAND, rule=None, step_workers=1):
    """`f(num_episodes) -> MixtureEnv` sharing one manifest source."""

    def f(num_episodes: int) -> MixtureEnv:
        return MixtureEnv(
            num_episodes, source, controlled=controlled, rule=rule, step_workers=step_workers
        )

    return f
