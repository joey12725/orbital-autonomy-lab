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

Abstention is not a rule on the native engine. An abstention (-1) applies the
manifest's `policy.fallback`, which is `defer` or `run_local` (crates/README.md,
"The decision boundary"; scenario `DecisionProfile.fallback`), never the
manifest's named rule policy. The mock, by contrast, applies its rule. So on an
environment that exposes `rule_choices` the default behaviour and continuation
policy is `EngineRule`: the deterministic choice of a named engine rule policy on
each row, submitted as an explicit menu index. `AbstainPolicy` is accepted as a
continuation only where abstention is known to apply the rule (the mock).

The fork-v1 teacher of protocol OAL-CPU-01 (sections 4 and 7) is built from the
same pieces: `fork_continuations` restores one snapshot per (candidate, salt),
applies the candidate to the sampled decision only and the frozen rule to every
other simultaneous request and to every later decision, and reads the focal
job's qualifying receipt, the executor's reserve crossing, the episode split
share and hard violations per continuation; `fork_v1_label` applies the
amended seven-step procedure (`fork-v1/2`: outcome-optimal set O, then the rule's
own choice, nominal bytes, lowest index); `validate_fork` checks a stored row.
"""

from __future__ import annotations

import math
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
    behaviour: str = "rule"  # "rule" (the engine rule, see EngineRule) or "random"
    max_samples_per_episode: int | None = None
    # The rule policy for behaviour and continuations on an environment with
    # `rule_choices` (None: the manifest's policy for each node's role).
    rule: str | None = None


class EngineRule:
    """What an engine rule policy chooses on each row, submitted as a menu index.

    `name=None` is the manifest's policy for each row's role. Rule policies keep
    no memory (crates/README.md), so the choice depends only on the row: the
    policy is deterministic and identical across matched continuations.
    """

    deterministic = True

    def __init__(self, name: str | None = None):
        self.name = name

    @property
    def label(self) -> str:
        return f"rule/{self.name or 'manifest'}"

    def choices(self, env, batch: DecisionBatch) -> np.ndarray:
        c = np.asarray(env.rule_choices(self.name), np.int16)
        if c.shape != (len(batch),):
            raise RuntimeError("rule_choices returned the wrong number of rows")
        return c


def _chooser(policy: Any):
    """A function (env, batch) -> choices for an EngineRule or any act-style policy."""
    if isinstance(policy, EngineRule):
        return policy.choices
    act = as_act_fn(policy)
    return lambda env, batch: act(batch)[0]


def default_rule_policy(env, rule: str | None = None):
    """The deterministic rule continuation for `env`: `EngineRule` where the engine
    exposes `rule_choices` (native: abstention would apply the fallback, not the
    rule), otherwise `AbstainPolicy` (the mock applies its rule on abstention)."""
    if hasattr(env, "rule_choices"):
        return EngineRule(rule)
    return AbstainPolicy()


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


def _run_to_end(env, choose, batch: DecisionBatch, first_override: dict[int, int]) -> int:
    """Step until every slot is done. `first_override` maps a row of `batch` to a
    forced choice. Returns the number of decisions submitted."""
    native_rule = (
        choose.__self__.name
        if hasattr(env, "run_to_end_with_rule")
        and isinstance(getattr(choose, "__self__", None), EngineRule)
        else None
    )
    use_native = hasattr(env, "run_to_end_with_rule") and isinstance(
        getattr(choose, "__self__", None), EngineRule
    )
    n = 0
    override = first_override
    while len(batch) > 0:
        if not override and use_native:
            return n + int(env.run_to_end_with_rule(native_rule))
        choices = np.asarray(choose(env, batch), np.int16).copy()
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
    main = env_factory(1)
    if behaviour_policy is None:
        if config.behaviour == "rule":
            behaviour_policy = default_rule_policy(main, config.rule)
        elif config.behaviour == "random":
            behaviour_policy = RandomValidPolicy(config.seed)
        else:
            raise ValueError(f"unknown behaviour {config.behaviour!r}")
    behave = _chooser(behaviour_policy)
    continuation_policy = continuation_policy or default_rule_policy(main, config.rule)
    if not getattr(continuation_policy, "deterministic", False):
        raise ValueError(
            "the continuation policy must be deterministic (declare deterministic = True); "
            "a stochastic one would give candidates different draws in the same continuation"
        )
    if isinstance(continuation_policy, AbstainPolicy) and hasattr(main, "rule_choices"):
        raise ValueError(
            "on the native engine an abstention applies the manifest fallback (defer or "
            "run_local), not a rule; pass EngineRule(name) as the continuation policy"
        )
    cont = _chooser(continuation_policy)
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
            choices = behave(main, batch)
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
        "continuation": getattr(continuation_policy, "label", type(continuation_policy).__name__),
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


# ----------------------------------------------------------------------------
# The fork-v1 teacher (protocol OAL-CPU-01, sections 4 and 7)
# ----------------------------------------------------------------------------

FORK_V1 = "fork-v1"
# Bump when the continuation protocol, the extracted outcomes or the label rule change.
# fork-v1/1: six steps, lowest menu index after nominal bytes. fork-v1/2 (OAL-CPU-01 amendment,
# docs/amendments-experiment-f.md ruling 1): the frozen rule's own choice r is preferred within
# the outcome-optimal set O before nominal bytes; r and O are stored with every row.
FORK_V1_REVISION = "fork-v1/2"
# Four re-keyed hidden futures, the same for every candidate of every row, in this order (the
# ruling requires exactly [1, 2, 3, 4]). Salt 0 is the identity (the behaviour run's own
# future, `reseed_future(j, 0)` changes nothing) and is reserved for that check.
FORK_V1_SALTS = (1, 2, 3, 4)
# Mean split shares closer than this to the maximum are an equal-share tie (step 2).
SHARE_TIE_TOLERANCE = 1e-9
# The seven steps of the amended procedure, in order. Steps 1-4 are outcome steps; their
# survivors are the outcome-optimal set O. The deciding step is the first that leaves one
# candidate.
OUTCOME_STEPS = ("violation", "share", "receipt", "trouble")
# The tie-break after O, in order. The one switch for the ruling: fork-v1/1 was
# ("input_bytes", "index").
TIE_BREAK = ("rule", "input_bytes", "index")
DECIDED_BY = (*OUTCOME_STEPS, *TIE_BREAK)
FORK_OUTCOMES = ("share", "receipt", "trouble", "violation")
# Per-candidate four-fork means stored with every row (the numeric targets).
FORK_MEANS = ("share", "receipt", "trouble")


def tensor_row_sha256(batch: DecisionBatch, i: int) -> str:
    """SHA-256 of one row's model tensors (the five observation blocks, in order)."""
    import hashlib

    h = hashlib.sha256()
    for k in OBS_FIELDS:
        a = np.ascontiguousarray(getattr(batch, k)[i])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Focal:
    """One sampled decision to fork: its routing key, the snapshot taken at its
    barrier, and the valid menu indices to try."""

    node: int
    seq: int
    blob: bytes
    candidates: tuple[int, ...]


def fork_continuations(
    env_factory: EnvFactory,
    focals: list[Focal],
    salts: tuple[int, ...] = FORK_V1_SALTS,
    continuation: Any = None,
) -> dict[str, Any]:
    """Run every (focal decision, candidate, salt) continuation to its end.

    Each continuation restores its focal snapshot into its own slot, re-keys the
    hidden future with the salt, applies the candidate to the focal row only and
    the continuation policy to every other row of that barrier and to every later
    decision. Returns per focal (in order) the per-candidate, per-salt outcomes,
    plus checks: every slot of a focal exposed the same record and tensors before
    the choice (`prefork_identical`), and whether the engine applied the candidate.
    """
    if len(set(salts)) != len(salts) or len(salts) < 2:
        raise ValueError(
            "fork-v1 needs at least two distinct salts: with k_effective = 1 every candidate "
            "sees one future and the label cannot average over hidden futures"
        )
    if not focals:
        return {"focals": [], "fork_transitions": 0, "continuations": 0}
    plan = [(fi, c, s) for fi, f in enumerate(focals) for c in f.candidates for s in salts]
    env = env_factory(len(plan))
    continuation = continuation or default_rule_policy(env)
    if not getattr(continuation, "deterministic", False):
        raise ValueError("the continuation policy must be deterministic")
    if isinstance(continuation, AbstainPolicy) and hasattr(env, "rule_choices"):
        raise ValueError("abstention applies the manifest fallback on the native engine")
    if not hasattr(env, "reseed_future"):
        raise NotImplementedError("fork-v1 needs reseed_future")
    choose = _chooser(continuation)
    if hasattr(env, "restore_many"):
        env.restore_many(
            [f.blob for f in focals],
            [(j, fi, int(s)) for j, (fi, _c, s) in enumerate(plan)],
        )
    else:
        for j, (fi, _c, s) in enumerate(plan):
            env.restore(j, focals[fi].blob)
            env.reseed_future(j, int(s))
    batch = DecisionBatch.coerce(env.observe())
    override: dict[int, int] = {}
    focal_row: dict[int, int] = {}
    for r in range(len(batch)):
        j = int(batch.keys[r, 0])
        fi, c, _s = plan[j]
        f = focals[fi]
        if int(batch.keys[r, 1]) == f.node and int(batch.keys[r, 2]) == f.seq:
            if j in focal_row:
                raise RuntimeError("a restored fork exposes its sampled decision twice")
            focal_row[j] = r
            override[r] = c
    if len(focal_row) != len(plan):
        raise RuntimeError("restored forks do not expose the sampled decision")
    row_list = list(focal_row.values())
    rec_list = env.records_json(row_list)
    seen: dict[int, tuple[str, str]] = {}
    identical = dict.fromkeys(range(len(focals)), True)
    for (j, r), rec_str in zip(focal_row.items(), rec_list, strict=True):
        fi = plan[j][0]
        sig = (rec_str, tensor_row_sha256(batch, r))
        if fi in seen and seen[fi] != sig:
            identical[fi] = False
        seen.setdefault(fi, sig)
    choices = np.asarray(choose(env, batch), np.int16).copy()
    for r, c in override.items():
        choices[r] = c
    n = len(batch)
    batch = DecisionBatch.coerce(env.step(choices))
    applied_raw = getattr(env, "last_applied", None)
    applied = {
        j: (None if applied_raw is None else int(np.asarray(applied_raw)[r]))
        for j, r in focal_row.items()
    }
    n += _run_to_end(env, choose, batch, {})
    if hasattr(env, "fork_outcomes"):
        focal_keys = [(int(focals[fi].node), int(focals[fi].seq)) for fi, _c, _s in plan]
        raw_rows = env.fork_outcomes(focal_keys)
        if len(raw_rows) != len(plan):
            raise RuntimeError(
                f"{len(plan) - len(raw_rows)} continuations ended without an outcome"
            )
        fast_outs = {ep: (share, viol, dig, lbl) for ep, share, viol, dig, lbl in raw_rows}
        result = []
        for fi, f in enumerate(focals):
            per_c = {
                c: {
                    "id": int(c),
                    **{k: [] for k in FORK_OUTCOMES},
                    "applied": [],
                    "applied_as": [],
                    "digest": [],
                }
                for c in f.candidates
            }
            for j, (pfi, c, _s) in enumerate(plan):
                if pfi != fi:
                    continue
                share, viol, dig, lbl = fast_outs[j]
                if lbl is None:
                    raise RuntimeError(f"no decision label for {(f.node, f.seq)}")
                receipt, trouble = lbl
                e = per_c[c]
                e["share"].append(float(share))
                e["receipt"].append(int(bool(receipt)))
                e["trouble"].append(int(bool(trouble)))
                e["violation"].append(int(viol > 0))
                e["applied"].append(applied[j] == c)
                e["applied_as"].append(applied[j])
                e["digest"].append(str(dig))
            rec, tsha = seen[fi]
            result.append(
                {
                    "candidates": [per_c[c] for c in f.candidates],
                    "record_json": rec,
                    "tensor_sha256": tsha,
                    "prefork_identical": identical[fi],
                }
            )
        return {"focals": result, "fork_transitions": n, "continuations": len(plan)}
    outs = {int(o["episode"]): o for o in outcome_rows(env.outcomes())}
    if len(outs) != len(plan):
        raise RuntimeError(f"{len(plan) - len(outs)} continuations ended without an outcome")
    result = []
    for fi, f in enumerate(focals):
        per_c = {
            c: {
                "id": int(c),
                **{k: [] for k in FORK_OUTCOMES},
                "applied": [],
                "applied_as": [],
                "digest": [],
            }
            for c in f.candidates
        }
        for j, (pfi, c, _s) in enumerate(plan):
            if pfi != fi:
                continue
            o = outs[j]
            labels = o["decision_outcomes"]
            if (f.node, f.seq) not in labels:
                raise RuntimeError(f"no decision label for {(f.node, f.seq)}")
            receipt, trouble = labels[(f.node, f.seq)]
            e = per_c[c]
            e["share"].append(float(o["split_share"]))
            e["receipt"].append(int(bool(receipt)))
            e["trouble"].append(int(bool(trouble)))
            e["violation"].append(int(o["hard_violations"] > 0))
            e["applied"].append(applied[j] == c)
            e["applied_as"].append(applied[j])
            e["digest"].append(str(o["digest"]))
        rec, tsha = seen[fi]
        result.append(
            {
                "candidates": [per_c[c] for c in f.candidates],
                "record_json": rec,
                "tensor_sha256": tsha,
                "prefork_identical": identical[fi],
            }
        )
    return {"focals": result, "fork_transitions": n, "continuations": len(plan)}


def _mean(xs) -> float:
    return math.fsum(float(x) for x in xs) / len(xs)


def candidate_means(c: dict) -> dict[str, float]:
    """The four-fork means of one candidate's stored per-salt outcomes."""
    return {k: _mean(c[k]) for k in FORK_MEANS}


def fork_v1_label(
    candidates: list[dict],
    tolerance: float = SHARE_TIE_TOLERANCE,
    rule_action: int | None = None,
    tie_break: tuple[str, ...] = TIE_BREAK,
) -> dict | None:
    """The categorical label of protocol OAL-CPU-01 section 7 as amended (`fork-v1/2`), or
    None to reject the row.

    1. Remove candidates with a hard violation in any continuation (empty: reject).
    2. Retain mean split shares within `tolerance` of the remaining maximum.
    3. Retain the maximum mean focal qualifying receipt among survivors.
    4. Retain the minimum mean executor reserve crossing. The survivors are O.
    5. If the rule's own choice `rule_action` (r) is in O, select it.
    6. Otherwise minimize nominal input bytes within O (the job's input for an offer, else 0).
    7. Resolve any remaining tie by the lowest menu index.

    Each candidate is a dict with `id`, `input_bytes` and per-continuation lists `share`,
    `receipt`, `trouble`, `violation`. Returns the target, the deciding step (the first that
    leaves one candidate), O (`optimal`), the excluded ids, r, whether r is in O, the
    candidates still tied before the deciding step, and the nominal bytes the target sends
    beyond the cheapest member of O (`bytes_excess`).
    """
    eligible = [c for c in candidates if not any(c["violation"])]
    excluded = sorted(int(c["id"]) for c in candidates if any(c["violation"]))
    if not eligible:
        return None
    pool = sorted(eligible, key=lambda c: int(c["id"]))
    decided: str | None = "violation" if len(pool) == 1 else None
    tied: list[int] = [int(c["id"]) for c in pool] if decided is None else []

    def step(name: str, keep) -> None:
        nonlocal pool, decided, tied
        before = [int(c["id"]) for c in pool]
        pool = [c for c in pool if keep(c)]
        if decided is None and len(pool) == 1:
            decided, tied = name, before

    best = max(_mean(c["share"]) for c in pool)
    step("share", lambda c: _mean(c["share"]) >= best - tolerance)
    top = max(_mean(c["receipt"]) for c in pool)
    step("receipt", lambda c: _mean(c["receipt"]) == top)
    low = min(_mean(c["trouble"]) for c in pool)
    step("trouble", lambda c: _mean(c["trouble"]) == low)
    optimal = [int(c["id"]) for c in pool]
    cheapest = min(int(c["input_bytes"]) for c in pool)
    for name in tie_break:
        if len(pool) == 1:
            break
        if name == "rule":
            if rule_action is not None and int(rule_action) in optimal:
                step("rule", lambda c: int(c["id"]) == int(rule_action))
        elif name == "input_bytes":
            low_b = min(int(c["input_bytes"]) for c in pool)
            step("input_bytes", lambda c, lb=low_b: int(c["input_bytes"]) == lb)
        elif name == "index":
            first = int(pool[0]["id"])
            step("index", lambda c, f0=first: int(c["id"]) == f0)
        else:
            raise ValueError(f"unknown tie-break step {name!r}")
    target = pool[0]
    return {
        "target": int(target["id"]),
        "decided_by": decided or "index",
        "tied": tied if decided not in ("violation", "share") else [],
        "excluded": excluded,
        "optimal": optimal,
        "rule_action": None if rule_action is None else int(rule_action),
        "rule_in_optimal": rule_action is not None and int(rule_action) in optimal,
        "bytes_excess": int(target["input_bytes"]) - cheapest,
    }


def transferred_input_bytes(record: dict, menu_index: int) -> int:
    """Nominal input bytes a menu entry sends away: the job's input for an offer, else 0."""
    entry = record["candidates"][menu_index]
    action = entry["action"]
    if isinstance(action, dict) and "offer" in action:
        return int(record["job"]["input_bytes"])
    return 0


LABEL_KEYS = (
    "target",
    "decided_by",
    "tied",
    "excluded",
    "optimal",
    "rule_action",
    "rule_in_optimal",
    "bytes_excess",
)


def validate_fork(fork: Any, menu_ids: list[int], target: Any) -> list[str]:
    """Problems with a stored fork-v1 target block; empty means valid. The label, r, O, the
    exclusions, the byte costs and the four-fork means are recomputed from the stored
    outcomes and must equal what is stored."""
    if not isinstance(fork, dict):
        return ["fork must be an object"]
    errors = []
    salts = fork.get("salts")
    if salts != list(FORK_V1_SALTS):
        return [
            (
                f"fork.salts must be exactly {list(FORK_V1_SALTS)} in order "
                "(k_effective = 1 or reordered salts fail)"
            )
        ]
    if fork.get("revision") != FORK_V1_REVISION:
        errors.append(f"fork.revision must be {FORK_V1_REVISION}")
    cands = fork.get("candidates")
    if not isinstance(cands, list) or [c.get("id") for c in cands if isinstance(c, dict)] != list(
        menu_ids
    ):
        return [*errors, "fork.candidates must list every menu id in order"]
    r = fork.get("rule_action")
    if type(r) is not int or r not in menu_ids:
        errors.append("fork.rule_action must be a valid menu id (abstention is not a rule choice)")
    k = len(salts)
    for c in cands:
        for name in FORK_OUTCOMES:
            v = c.get(name)
            if not isinstance(v, list) or len(v) != k:
                errors.append(f"fork candidate {c['id']}: {name} needs {k} values")
                continue
            lo_hi_ok = all(
                isinstance(x, (int, float))
                and not isinstance(x, bool)
                and math.isfinite(x)
                and 0 <= x <= 1
                for x in v
            )
            if not lo_hi_ok or (name != "share" and any(x not in (0, 1) for x in v)):
                errors.append(f"fork candidate {c['id']}: {name} values out of range")
        b = c.get("input_bytes")
        if type(b) is not int or b < 0:
            errors.append(f"fork candidate {c['id']}: input_bytes must be a non-negative integer")
    if errors:
        return errors
    for c in cands:
        if c.get("mean") != candidate_means(c):
            errors.append(f"fork candidate {c['id']}: stored means differ from the outcomes")
    label = fork_v1_label(cands, fork.get("tie_tolerance", SHARE_TIE_TOLERANCE), r)
    if label is None:
        return ["every candidate violates a hard constraint; the row must be rejected"]
    if label["target"] != target:
        errors.append(f"target {target!r} is not the fork-v1 label {label['target']}")
    stored = fork.get("label")
    if not isinstance(stored, dict) or any(stored.get(k) != label[k] for k in LABEL_KEYS):
        errors.append("fork.label does not match the recomputed label")
    return errors
