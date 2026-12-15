"""Machinery shared by the RL trainers: configs, the wave loop, budgets,
checkpoints with optimizer and RNG state, and the evaluation policy object."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from oal.env import (
    DecisionBatch,
    EnvFactory,
    Rollout,
    backend_label,
    backend_name,
    collect_episodes,
    derive_seeds,
    obs_shapes,
)
from oal.rl.networks import CandidateScorer, build_net, masked_argmax, to_tensors


@dataclass
class TrainConfig:
    """Fields every RL trainer shares. Budgets count whole waves of episodes.

    Exactly one stopping rule applies: `max_transitions` (the interaction budget
    across all nodes, the one to use when comparing methods) or `max_episodes`.
    Episode length depends on the policy, so an episode cap would stop methods
    at different transition counts; setting both is rejected.
    """

    episodes_per_wave: int = 16
    max_episodes: int | None = None
    max_transitions: int | None = None
    hidden: int = 64
    recurrent: bool = False
    gru_hidden: int = 32
    lr: float = 1e-3
    max_grad_norm: float = 1.0
    threads: int = 2
    checkpoint_every: int = 0  # waves; 0 = only at the end


class RLPolicy:
    """Evaluation policy over a trained scorer. Greedy masked argmax by default."""

    def __init__(self, net: CandidateScorer, name: str, greedy: bool = True, seed: int = 0):
        self.net = net.eval()
        self.name = name
        self.greedy = greedy
        self.deterministic = greedy  # greedy rows depend only on their own observation
        self.rng = np.random.default_rng(seed)

    @torch.inference_mode()
    def act(self, batch: DecisionBatch) -> np.ndarray:
        if len(batch) == 0:
            return np.zeros(0, np.int16)
        obs = to_tensors(batch.obs())
        scores, _ = self.net.forward_obs(obs)
        if self.greedy:
            return masked_argmax(scores, obs["valid"]).numpy().astype(np.int16)
        from oal.rl.networks import masked_log_softmax

        p = masked_log_softmax(scores, obs["valid"]).exp().double().numpy()
        return sample_rows(p, batch.valid, self.rng)

    def act_with_info(self, batch: DecisionBatch):
        return self.act(batch), {}


def sample_rows(probs: np.ndarray, valid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF sampling per row with one uniform draw per row; -1 if no valid slot."""
    u = 1.0 - rng.random(probs.shape[0])  # in (0, 1], so a zero-probability slot is never hit
    p = np.where(valid, probs, 0.0)
    cdf = np.cumsum(p, axis=1)
    idx = (cdf < (u * cdf[:, -1])[:, None]).sum(axis=1)
    idx = np.minimum(idx, probs.shape[1] - 1)
    rows = np.arange(len(idx))
    bad = ~valid[rows, idx]
    idx[bad] = np.argmax(p[bad], axis=1)  # guard against rounding at the last slot
    out = idx.astype(np.int16)
    out[~valid.any(axis=1)] = -1
    return out


def wave_stats(ro: Rollout) -> dict[str, Any]:
    """Accounting of one collected wave: submitted decisions, applied-action mismatches
    (the engine applied something other than the proposal, including -1 when nothing was
    applied), abstentions, and the engine's fallback, stale-choice and violation counts."""
    tr = ro.transitions
    out = ro.outcomes

    def total(key: str) -> int:
        return int(sum(int(o.get(key, 0)) for o in out))

    return {
        "wave_decisions": int(ro.num_transitions),
        "wave_episodes": len(out),
        "applied_mismatch": int((tr.applied != tr.proposed).sum()),
        "applied_none": int((tr.applied < 0).sum()),
        "proposed_abstain": int((tr.proposed < 0).sum()),
        "no_valid_slot": int((~tr.valid.any(axis=1)).sum()),
        "engine_fallbacks": total("fallbacks"),
        "stale_choices": total("stale_choices"),
        "timed_out": total("timed_out"),
        "hard_violations": total("hard_violations"),
    }


def rng_state(rng: np.random.Generator) -> dict:
    return rng.bit_generator.state


def set_rng_state(rng: np.random.Generator, state: dict) -> None:
    rng.bit_generator.state = state


class Trainer:
    """One wave = one batch of episodes collected with the current policy, then updates."""

    algo = "base"
    config_cls = TrainConfig

    def __init__(self, env_factory: EnvFactory, config: TrainConfig, seed: int):
        self.config = config
        self.seed = int(seed)
        torch.set_num_threads(config.threads)
        self.env_factory = env_factory
        if config.max_episodes is not None and config.max_transitions is not None:
            raise ValueError(
                "set max_transitions or max_episodes, not both: an episode cap would stop "
                "methods at different transition counts"
            )
        self.env = env_factory(config.episodes_per_wave)
        self.net = self.build_net()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=config.lr)
        self.rng = np.random.default_rng([self.seed, 0x52_4C])
        self.wave = 0
        self.episodes = 0
        self.transitions = 0
        self.updates = 0
        # Episode seeds of a wave: `derive_seeds(seed, wave, n)` unless a harness sets its own
        # stream (`seed_stream(wave, n)`). Not part of a checkpoint: a resumed run sets it again.
        self.seed_stream = None
        # Wall seconds by part (environment, inference, optimization) and the accounting of
        # the last collected wave. Harness metadata; never part of the metrics or checkpoints.
        self.timing = {"environment": 0.0, "inference": 0.0, "optimization": 0.0}
        self.last_wave_stats: dict[str, Any] = {}

    def build_net(self) -> CandidateScorer:
        c = self.config
        return build_net(
            self.seed,
            c.hidden,
            c.recurrent,
            c.gru_hidden,
            feature_names=self.env.feature_names,
            shapes=obs_shapes(self.env),
        )

    # -- budget -------------------------------------------------------------

    def finished(self) -> bool:
        c = self.config
        if c.max_transitions is not None:
            return self.transitions >= c.max_transitions
        if c.max_episodes is not None:
            return self.episodes >= c.max_episodes
        raise ValueError("no budget: set max_transitions or max_episodes")

    # -- one iteration ------------------------------------------------------

    def episode_seeds(self, wave: int) -> np.ndarray:
        n = self.config.episodes_per_wave
        if self.seed_stream is not None:
            return np.asarray(self.seed_stream(wave, n), np.uint64)
        return derive_seeds(self.seed, wave, n)

    def collect(self, act_fn, *, include_next_obs: bool = True) -> Rollout:
        seeds = self.episode_seeds(self.wave)
        prefetch = getattr(self.env, "prefetch", None)
        if prefetch is not None:  # generate the next wave's parents while this one runs
            prefetch(self.episode_seeds(self.wave + 1))
        spent = [0.0]

        def timed(batch):
            t = time.perf_counter()
            out = act_fn(batch)
            spent[0] += time.perf_counter() - t
            return out

        t0 = time.perf_counter()
        ro = collect_episodes(self.env, timed, seeds, include_next_obs=include_next_obs)
        total = time.perf_counter() - t0
        self.timing["inference"] += spent[0]
        self.timing["environment"] += total - spent[0]
        self.last_wave_stats = wave_stats(ro)
        self.wave += 1
        self.episodes += len(ro.outcomes)
        self.transitions += ro.num_transitions
        return ro

    def timed_iteration(self) -> dict[str, Any]:
        """`iteration()` with its wall time split: whatever is not spent collecting the
        wave (environment and inference) is counted as optimization."""
        before = self.timing["environment"] + self.timing["inference"]
        t0 = time.perf_counter()
        m = self.iteration()
        dt = time.perf_counter() - t0
        after = self.timing["environment"] + self.timing["inference"]
        self.timing["optimization"] += dt - (after - before)
        return m

    def iteration(self) -> dict[str, Any]:
        raise NotImplementedError

    def policy(self, greedy: bool = True) -> RLPolicy:
        return RLPolicy(self.net, self.algo, greedy=greedy)

    # -- checkpoints --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "algo": self.algo,
            "config": asdict(self.config),
            "seed": self.seed,
            "wave": self.wave,
            "episodes": self.episodes,
            "transitions": self.transitions,
            "updates": self.updates,
            "shapes": {k: list(v) for k, v in self.net.shapes.items()},
            "model": self.net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "np_rng": rng_state(self.rng),
            "torch_rng": torch.get_rng_state(),
            "backend": backend_name(self.env),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["algo"] != self.algo:
            raise ValueError(f"checkpoint is {state['algo']}, trainer is {self.algo}")
        saved = state.get("shapes")
        if saved is None or obs_shapes(saved) != self.net.shapes:
            raise ValueError(
                f"checkpoint layout {saved} does not match the environment's {self.net.shapes}"
            )
        mine = getattr(self.net, "presence_col", None)
        if mine is not None and not torch.equal(state["model"]["presence_col"], mine):
            raise ValueError("checkpoint was trained with a different history presence column")
        self.wave = state["wave"]
        self.episodes = state["episodes"]
        self.transitions = state["transitions"]
        self.updates = state["updates"]
        self.net.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        set_rng_state(self.rng, state["np_rng"])
        torch.set_rng_state(state["torch_rng"])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.state_dict(), tmp)
        tmp.replace(path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, env_factory: EnvFactory, **overrides):
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = cls.config_cls(**{**state["config"], **overrides})
        trainer = cls(env_factory, cfg, state["seed"])
        trainer.load_state_dict(state)
        return trainer


def load_policy(path: str | Path, greedy: bool = True) -> RLPolicy:
    """Build an evaluation policy from any RL checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    c = state["config"]
    if "shapes" not in state:
        raise ValueError(f"{path} records no observation shapes; it predates env.shapes")
    col = state["model"].get("presence_col")
    net = build_net(
        0,
        c["hidden"],
        c["recurrent"],
        c["gru_hidden"],
        presence_col=None if col is None else int(col),
        shapes=obs_shapes(state["shapes"]),
    )
    net.load_state_dict(state["model"])
    return RLPolicy(net, state["algo"], greedy=greedy)


def run_training(trainer: Trainer, out_dir: str | Path | None = None, log=None) -> dict[str, Any]:
    """Run iterations until the budget is reached. With `out_dir`, append one line
    per wave to metrics.jsonl (labelled with the backend, and the notice on the
    mock) and write checkpoints/latest.pt (plus periodic ones)."""
    out = Path(out_dir) if out_dir is not None else None
    label = backend_label(trainer.env)
    if out is not None:
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    history = []
    t0 = time.perf_counter()
    while not trainer.finished():
        m = trainer.iteration()
        m["wall_s"] = round(time.perf_counter() - t0, 3)
        history.append(m)
        if out is not None:
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps({**m, **label}, sort_keys=True) + "\n")
            every = trainer.config.checkpoint_every
            if every and trainer.wave % every == 0:
                trainer.save(out / "checkpoints" / f"wave_{trainer.wave:05d}.pt")
        if log is not None:
            log(m)
    if out is not None:
        trainer.save(out / "checkpoints" / "latest.pt")
    last = history[-1] if history else {}
    return {
        "algo": trainer.algo,
        "waves": trainer.wave,
        "episodes": trainer.episodes,
        "transitions": trainer.transitions,
        "updates": trainer.updates,
        "budget_transitions": trainer.config.max_transitions,
        "budget_episodes": trainer.config.max_episodes,
        "final_train_share": last.get("train_share"),
        "history": history,
        "backend": backend_name(trainer.env),
    }
