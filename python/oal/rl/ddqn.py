"""Independent Double DQN over the shared candidate scorer.

Every node learns from its own transitions with one shared set of weights. The
target for a transition t of a node is the n-step return along that node's own
chain of decisions (gamma = 1, reward only at the node's last transition):

    y_t = sum_{i<n} r_{t+i} + [chain continues] * Q_target(o', argmax_{a valid} Q_online(o', a))

where o' is the observation n decisions later. If o' offers no valid slot (the
engine applies its rule there), the target extends through it to the next
observation of the chain that offers a choice, or to the end of the chain, so a
forced step never bootstraps from an empty max. Actions are those applied by the
environment after revalidation. Exploration is epsilon-greedy over valid slots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from oal.env import (
    OBS_DTYPES,
    OBS_FIELDS,
    EnvFactory,
    Shapes,
    Transitions,
    nstep_targets,
    obs_shapes,
)
from oal.rl.common import TrainConfig, Trainer, run_training
from oal.rl.networks import masked_argmax, to_tensors


@dataclass
class DDQNConfig(TrainConfig):
    batch_size: int = 128
    replay_capacity: int = 50_000
    n_step: int = 5
    gamma: float = 1.0
    learning_starts: int = 256  # transitions in replay before the first update
    updates_per_wave: int = 16
    target_update_every: int = 200  # gradient updates between hard target syncs
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_transitions: int = 6_000
    huber_delta: float = 1.0
    lr: float = 3e-4


class Replay:
    """Fixed-capacity ring buffer of n-step items, stored as numpy arrays."""

    def __init__(self, capacity: int, shapes: Shapes):
        self.capacity = capacity
        self.size = 0
        self.ptr = 0
        self.data: dict[str, np.ndarray] = {}
        s = obs_shapes(shapes)
        for k in OBS_FIELDS:
            self.data[k] = np.zeros((capacity, *s[k]), OBS_DTYPES[k])
            self.data["boot_" + k] = np.zeros((capacity, *s[k]), OBS_DTYPES[k])
        self.data["action"] = np.zeros(capacity, np.int64)
        self.data["ret"] = np.zeros(capacity, np.float32)
        self.data["disc"] = np.zeros(capacity, np.float32)  # 0 when the chain ended

    def add(self, items: dict[str, np.ndarray]) -> None:
        n = len(items["action"])
        cap = self.capacity
        for i in range(0, n, cap):
            end = min(i + cap, n)
            m = end - i
            p = self.ptr
            if p + m <= cap:
                for k, v in items.items():
                    self.data[k][p : p + m] = v[i:end]
            else:
                first = cap - p
                for k, v in items.items():
                    self.data[k][p:cap] = v[i : i + first]
                    self.data[k][: m - first] = v[i + first : end]
            self.ptr = (p + m) % cap
            self.size = min(self.size + m, cap)

    def sample(self, rng: np.random.Generator, batch: int) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, batch)
        return {k: v[idx] for k, v in self.data.items()}

    def state(self) -> dict[str, Any]:
        return {
            "size": self.size,
            "ptr": self.ptr,
            "data": {k: v[: self.size].copy() for k, v in self.data.items()},
        }

    def load(self, state: dict[str, Any]) -> None:
        self.size, self.ptr = state["size"], state["ptr"]
        for k, v in state["data"].items():
            self.data[k][: self.size] = v


def _nstep_boot_from_obs(tr: Transitions, n: int, gamma: float):
    """n-step returns and bootstrap observation indices directly from `tr`'s own observations
    when `collect_episodes(..., include_next_obs=False)` was used."""
    total = len(tr)
    by_chain: dict[int, list[int]] = {}
    for t, c in enumerate(tr.chain.tolist()):
        by_chain.setdefault(c, []).append(t)
    g = np.zeros(total, np.float64)
    boot_obs = np.full(total, -1, np.int64)
    disc = np.zeros(total, np.float64)
    has_choice = tr.valid.any(axis=1).tolist()
    done_l = tr.done.tolist()
    rew_l = tr.reward.tolist()
    unit_gamma = gamma == 1.0
    for idxs in by_chain.values():
        m = len(idxs)
        for j, t in enumerate(idxs):
            last = min(j + n, m) - 1
            while last < m - 1 and not has_choice[idxs[last + 1]]:
                last += 1
            if unit_gamma:
                s = 0.0
                for k in range(j, last + 1):
                    s += rew_l[idxs[k]]
                g[t] = s
                if last < m - 1 and not done_l[idxs[last]]:
                    boot_obs[t] = idxs[last + 1]
                    disc[t] = 1.0
            else:
                g[t] = sum(gamma**i * float(rew_l[idxs[j + i]]) for i in range(last - j + 1))
                if last < m - 1 and not done_l[idxs[last]]:
                    boot_obs[t] = idxs[last + 1]
                    disc[t] = gamma ** (last - j + 1)
    return g, boot_obs, disc


def nstep_items(tr: Transitions, n: int, gamma: float) -> dict[str, np.ndarray]:
    if len(tr.next_valid) == 0 and len(tr) > 0:
        g, boot_obs, disc = _nstep_boot_from_obs(tr, n, gamma)
        keep = tr.applied >= 0
        boot_k = boot_obs[keep]
        has_k = boot_k >= 0
        safe_k = np.where(has_k, boot_k, 0)
        items = {k: getattr(tr, k)[keep] for k in OBS_FIELDS}
        for k in OBS_FIELDS:
            b = getattr(tr, k)[safe_k].copy()
            b[~has_k] = 0
            items["boot_" + k] = b
        items["action"] = tr.applied[keep].astype(np.int64)
        items["ret"] = g[keep].astype(np.float32)
        items["disc"] = np.where(has_k, disc[keep], 0.0).astype(np.float32)
        return items
    g, boot, disc = nstep_targets(tr, n, gamma, extend_past_no_choice=True)
    keep = tr.applied >= 0
    boot_k = boot[keep]
    has_k = boot_k >= 0
    safe_k = np.where(has_k, boot_k, 0)
    items = {k: getattr(tr, k)[keep] for k in OBS_FIELDS}
    for k in OBS_FIELDS:
        b = getattr(tr, "next_" + k)[safe_k].copy()
        b[~has_k] = 0
        items["boot_" + k] = b
    items["action"] = tr.applied[keep].astype(np.int64)
    items["ret"] = g[keep].astype(np.float32)
    items["disc"] = np.where(has_k, disc[keep], 0.0).astype(np.float32)
    return items


@torch.no_grad()
def double_dqn_target(online, target, boot: dict[str, torch.Tensor], ret, disc) -> torch.Tensor:
    """y = ret + disc * Q_target(o', argmax_{a valid in o'} Q_online(o', a)).

    The next action is chosen by the online network under the next observation's
    mask and evaluated by the target network. Rows whose bootstrap observation
    offers no valid slot contribute no continuation value (their `disc` is 0 by
    construction of `nstep_items`).
    """
    q_next_online, _ = online.forward_obs(boot)
    a_next = masked_argmax(q_next_online, boot["valid"])
    q_next_target, _ = target.forward_obs(boot)
    q_next = q_next_target.gather(1, a_next.clamp(min=0)[:, None]).squeeze(1)
    q_next = torch.where(a_next >= 0, q_next, 0.0)
    return ret + disc * q_next


class DDQNTrainer(Trainer):
    algo = "ddqn"
    config_cls = DDQNConfig

    def __init__(self, env_factory: EnvFactory, config: DDQNConfig, seed: int):
        super().__init__(env_factory, config, seed)
        self.target = self.build_net()
        self.target.load_state_dict(self.net.state_dict())
        shapes = obs_shapes(self.env)
        self.replay = Replay(config.replay_capacity, shapes)
        bs = config.batch_size
        self._sample_buf: dict[str, np.ndarray] = {
            k: np.empty((bs, *v.shape[1:]), v.dtype) for k, v in self.replay.data.items()
        }
        self._sample_obs = to_tensors({k: self._sample_buf[k] for k in OBS_FIELDS})
        self._sample_boot = to_tensors({k: self._sample_buf["boot_" + k] for k in OBS_FIELDS})
        self._sample_action = torch.from_numpy(self._sample_buf["action"])
        self._sample_ret = torch.from_numpy(self._sample_buf["ret"])
        self._sample_disc = torch.from_numpy(self._sample_buf["disc"])

    def epsilon(self) -> float:
        c = self.config
        frac = min(1.0, self.transitions / max(1, c.eps_decay_transitions))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.inference_mode()
    def act(self, batch):
        eps = self.epsilon()
        sj = torch.from_numpy(batch.self_job)
        pr = torch.from_numpy(batch.peers)
        hi = torch.from_numpy(batch.history)
        ca = torch.from_numpy(batch.candidates)
        valid = torch.from_numpy(batch.valid)
        q, _ = self.net(sj, pr, hi, ca)
        greedy = masked_argmax(q, valid).numpy()
        explore = self.rng.random(len(batch)) < eps
        out = greedy.astype(np.int16)
        for i in np.flatnonzero(explore):
            idx = np.flatnonzero(batch.valid[i])
            if idx.size:
                out[i] = idx[self.rng.integers(idx.size)]
        return out, {}

    def update(self) -> float:
        c = self.config
        idx = self.rng.integers(0, self.replay.size, c.batch_size)
        buf = self._sample_buf
        for k, v in self.replay.data.items():
            np.take(v, idx, axis=0, out=buf[k])
        q, _ = self.net.forward_obs(self._sample_obs)
        q_a = q.gather(1, self._sample_action[:, None]).squeeze(1)
        y = double_dqn_target(
            self.net, self.target, self._sample_boot, self._sample_ret, self._sample_disc
        )
        loss = F.huber_loss(q_a, y, delta=c.huber_delta)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
        self.opt.step()
        self.updates += 1
        if self.updates % c.target_update_every == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss.detach())

    def iteration(self) -> dict[str, Any]:
        c = self.config
        eps = self.epsilon()
        ro = self.collect(self.act, include_next_obs=False)
        self.replay.add(nstep_items(ro.transitions, c.n_step, c.gamma))
        losses = []
        if self.replay.size >= c.learning_starts:
            for _ in range(c.updates_per_wave):
                losses.append(self.update())
        shares = [o["split_share"] for o in ro.outcomes]
        return {
            "wave": self.wave,
            "episodes": self.episodes,
            "transitions": self.transitions,
            "updates": self.updates,
            "epsilon": round(eps, 4),
            "train_share": float(np.mean(shares)),
            "loss": float(np.mean(losses)) if losses else None,
            "replay": self.replay.size,
        }

    def state_dict(self) -> dict[str, Any]:
        s = super().state_dict()
        s["target"] = self.target.state_dict()
        s["replay"] = self.replay.state()
        return s

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.target.load_state_dict(state["target"])
        self.replay.load(state["replay"])


def train(env_factory: EnvFactory, config: DDQNConfig, seed: int, out_dir=None) -> dict:
    """Train Independent Double DQN; returns metrics and saves a checkpoint when out_dir is set."""
    return run_training(DDQNTrainer(env_factory, config, seed), out_dir)
