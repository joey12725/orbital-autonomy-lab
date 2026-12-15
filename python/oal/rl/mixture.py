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
- `MixtureEnv` presents one native `oal_engine.BatchEnv` with one manifest per slot as one batched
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

from oal.env import DecisionBatch, obs_shapes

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

    `generator="native"` (the default when the native module has it) generates in process
    through `oal_engine.SplitFamilies`, which prints exactly the text `oal episode` prints
    (`test_native_generator_matches_oal_episode`) without a subprocess per parent;
    `generator="oal"` runs the binary. The binary is required either way: its hash keys the
    cache and the run fingerprints.
    """

    def __init__(
        self,
        oal_bin: str | Path | None = None,
        families_dir: str | Path = FAMILIES_DIR,
        workers: int = 1,
        cache_dir: str | Path | None = None,
        generator: str = "native",
    ):
        b = Path(oal_bin) if oal_bin is not None else find_oal_bin()
        if b is None or not b.is_file():
            raise FileNotFoundError(
                "the `oal` binary is needed to generate split parents: build it with "
                "`cargo build --release -p oal-cli` or set OAL_BIN"
            )
        self.oal_bin = b
        self.families_dir = Path(families_dir)
        # The build identity every runner uses (oal.program.freeze.binary_sha256).
        from oal.program.freeze import binary_sha256

        self.binary_sha256 = binary_sha256(b)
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
        if generator not in ("native", "oal"):
            raise ValueError(f"generator must be 'native' or 'oal', got {generator!r}")
        self._native = None
        if generator == "native":
            try:
                import oal_engine
            except ImportError:
                oal_engine = None
            if oal_engine is not None and hasattr(oal_engine, "SplitFamilies"):
                self._native = oal_engine.SplitFamilies(str(self.families_dir))
        self.generator = "native" if self._native is not None else "oal"
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self._futures: dict[tuple[str, str, int], Future] = {}
        self._ep_futures: dict[tuple[str, str, int, str | None], Future] = {}
        self.wait_s = 0.0
        self.generated = 0

    @property
    def can_load_episodes(self) -> bool:
        return (
            self._native is not None and self.cache_dir is None and hasattr(self._native, "episode")
        )

    def _load_episode(self, key: tuple[str, str, int, str | None]):
        f, r, s, rule = key
        overrides = {"policy.default": rule} if rule else None
        ep = self._native.episode(f, r, int(s), overrides)
        self.generated += 1
        return ep

    def prefetch_episodes(
        self, keys: Sequence[tuple[str, str, int]], rule: str | None = None
    ) -> None:
        for k in keys:
            ek = (str(k[0]), str(k[1]), int(k[2]), rule)
            if ek not in self._ep_futures:
                self._ep_futures[ek] = self._pool.submit(self._load_episode, ek)

    def get_episodes(
        self, keys: Sequence[tuple[str, str, int]], rule: str | None = None
    ) -> list[Any]:
        self.prefetch_episodes(keys, rule)
        out = []
        for k in keys:
            ek = (str(k[0]), str(k[1]), int(k[2]), rule)
            t0 = time.perf_counter()
            fut = self._ep_futures.pop(ek, None)
            ep = fut.result() if fut is not None else self._load_episode(ek)
            self.wait_s += time.perf_counter() - t0
            out.append(ep)
        return out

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
        if self._native is not None:
            text = self._native.manifest(f, r, int(s))
            self.generated += 1
            if p is not None:
                tmp = p.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(text)
                tmp.replace(p)
            return text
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

    A wave is one native `oal_engine.BatchEnv` holding one manifest per slot, so a step is one
    native call for every slot (validated whole before any slot advances, GIL released,
    `step_workers` threads). Slot i runs exactly as the single slot of
    `BatchEnv(manifest_i, 1)` would; `test_mixture_slots_match_single_slot_engines` checks
    the scenario and chain digests per slot against that path.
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
        self.step_workers = max(1, int(step_workers))
        self._env: Any = None
        self._n_rows = 0
        self._seeds = np.zeros(self.num_episodes, np.uint64)
        self._labels: list[tuple[str, str]] = [("", "")] * self.num_episodes
        # Asset IDs of the roles in each slot's parent, from the generator's header.
        self.role_assets: list[dict[str, int]] = [{} for _ in range(self.num_episodes)]
        self.shapes = obs_shapes(oal_engine.shapes())
        self.feature_names = oal_engine.feature_names()
        self.schema_digest = str(oal_engine.schema_digest())
        # Wall seconds by part, for the calibration's time split.
        self.timing = {"generate_wait": 0.0, "construct": 0.0, "engine": 0.0}

    # -- the parent of a slot -------------------------------------------------

    def spec_of(self, seed: int) -> tuple[str, str]:
        return self.conditions[condition_of(seed, self.conditions)]

    def prefetch(self, seeds: Sequence[int]) -> None:
        keys = [(*self.spec_of(int(s)), int(s)) for s in seeds]
        if self.source.can_load_episodes:
            self.source.prefetch_episodes(keys, self.rule)
        else:
            self.source.prefetch(keys)

    # -- the BatchEnv contract -----------------------------------------------

    @property
    def done(self) -> np.ndarray:
        if self._env is None:
            return np.ones(self.num_episodes, bool)
        return np.asarray(self._env.done, bool)

    @property
    def last_applied(self) -> np.ndarray:
        if self._env is None:
            return np.zeros(0, np.int16)
        return np.asarray(self._env.last_applied, np.int16)

    @property
    def physics_digests(self) -> list[str]:
        """The physics digest of each slot's manifest in the current wave."""
        return [] if self._env is None else list(self._env.physics_digests)

    def _make(self, texts: list[str]):
        overrides = {"policy.default": self.rule} if self.rule else None
        controlled = self.controlled if isinstance(self.controlled, str) else list(self.controlled)
        kwargs: dict[str, Any] = {"controlled": controlled, "workers": self.step_workers}
        if overrides:
            kwargs["overrides"] = overrides
        return self._mod.BatchEnv(list(texts), len(texts), **kwargs)

    def reset(self, seeds) -> DecisionBatch:
        seeds = np.asarray(seeds, np.uint64)
        if seeds.shape != (self.num_episodes,):
            raise ValueError(f"reset needs {self.num_episodes} seeds, got {seeds.shape}")
        if len(set(seeds.tolist())) != len(seeds):
            raise ValueError("seeds of one batch must be distinct")
        specs = [self.spec_of(int(s)) for s in seeds]
        keys = [(f, r, int(s)) for (f, r), s in zip(specs, seeds)]
        if self.source.can_load_episodes:
            w0 = self.source.wait_s
            episodes = self.source.get_episodes(keys, self.rule)
            self.timing["generate_wait"] += self.source.wait_s - w0
            if self._env is None:
                t0 = time.perf_counter()
                env = self._make(episodes)
                self.timing["construct"] += time.perf_counter() - t0
                t0 = time.perf_counter()
                b = env.reset(seeds)
                self.timing["engine"] += time.perf_counter() - t0
                self._env = env
            else:
                t0 = time.perf_counter()
                b = self._env.reset_mixed(episodes, seeds)
                self.timing["engine"] += time.perf_counter() - t0
            self._seeds = seeds.copy()
            self._labels = specs
            self.role_assets = [ep.role_assets for ep in episodes]
            return self._emit(b)
        w0 = self.source.wait_s
        texts = self.source.get_many(keys)
        self.timing["generate_wait"] += self.source.wait_s - w0
        t0 = time.perf_counter()
        self._env = None
        env = self._make(texts)
        self.timing["construct"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        b = env.reset(seeds)
        self.timing["engine"] += time.perf_counter() - t0
        self._env = env
        self._seeds = seeds.copy()
        self._labels = specs
        self.role_assets = [manifest_roles(t).get("assets", {}) for t in texts]
        return self._emit(b)

    def step(self, choices) -> DecisionBatch:
        choices = np.asarray(choices, np.int16)
        if choices.shape != (self._n_rows,):
            raise ValueError(f"step needs {self._n_rows} choices, got {choices.shape[0]}")
        t0 = time.perf_counter()
        b = self._env.step(choices)
        self.timing["engine"] += time.perf_counter() - t0
        return self._emit(b)

    def _emit(self, b) -> DecisionBatch:
        out = DecisionBatch.coerce(b)
        self._n_rows = len(out)
        return out

    def outcomes(self) -> dict[str, Any]:
        """Rows for episodes that ended since the last call, with the slot as `episode` and
        the parent's condition (`family`, `regime`, `condition`) attached."""
        if self._env is None:
            return {}
        out = dict(self._env.outcomes())
        if not out or len(out["episode"]) == 0:
            return {}
        rows: list[dict[str, Any]] = []
        for j, slot in enumerate(np.asarray(out["episode"]).tolist()):
            i = int(slot)
            row = {k: v[j] for k, v in out.items()}
            row["episode"] = i
            row["seed"] = int(self._seeds[i])
            f, r = self._labels[i]
            row["family"], row["regime"] = f, r
            row["condition"] = condition_label(f, r)
            rows.append(row)
        return {k: [r[k] for r in rows] for k in rows[0]}

    def rule_choices(self, name: str | None = None) -> np.ndarray:
        """What a rule policy chooses on each row of the current batch."""
        if self._env is None:
            return np.zeros(0, np.int16)
        return np.asarray(self._env.rule_choices(name), np.int16)

    def records_json(self, rows=None) -> list[str]:
        if self._env is None:
            return []
        out = list(self._env.records_json(None))
        return out if rows is None else [out[int(r)] for r in rows]

    def close(self) -> None:
        self._env = None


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
