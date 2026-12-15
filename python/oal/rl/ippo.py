"""Independent PPO and recurrent independent PPO over the shared candidate scorer.

Each node acts from its own observation with shared weights and a local critic
V(o) on the same context. With the episode return R given only to each node's
last transition and gamma = 1, the return of every transition is R, and the
advantage is the Monte Carlo estimate A = R - V(o). Advantages are normalized
over each wave's transitions (an update statistic, not a network layer). The
policy loss is the clipped surrogate (clip 0.2) with an entropy bonus over the
valid slots.
A sampled action that the engine replaced at application (revalidation or fallback) earns
no policy credit (`applied_advantages`): the return that followed is the applied action's.

Recurrent IPPO differs only in the history encoder: a GRU (32 units) unrolled
over the same bounded 8-event window, from a zero state for every observation,
so each node has its own state and the state is reset per window. Persistent
memory across decisions is a separate experiment and is not implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from oal.env import OBS_FIELDS, EnvFactory, returns_to_go
from oal.rl.common import TrainConfig, Trainer, run_training, sample_rows
from oal.rl.networks import masked_entropy, masked_log_softmax, to_tensors


@dataclass
class IPPOConfig(TrainConfig):
    epochs: int = 4
    minibatch_size: int = 128
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    normalize_advantage: bool = True
    max_grad_norm: float = 0.5


@dataclass
class RecurrentIPPOConfig(IPPOConfig):
    """Identical to IPPOConfig except for the history encoder, so neither
    variant gets more updates per transition by default."""

    recurrent: bool = True
    gru_hidden: int = 32


def advantages(ret: np.ndarray, old_value: np.ndarray, normalize: bool) -> np.ndarray:
    """Monte Carlo advantage A = R - V(o), optionally standardized over the wave."""
    adv = np.asarray(ret, np.float64) - np.asarray(old_value, np.float64)
    if normalize and adv.size > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv.astype(np.float32)


def applied_advantages(
    ret: np.ndarray, old_value: np.ndarray, applied_as_proposed: np.ndarray, normalize: bool
) -> np.ndarray:
    """Advantages that credit only actions the engine applied as sampled.

    When revalidation or fallback replaced a sampled action (or nothing was applied), the
    return that followed belongs to the applied action, not to the sampled one, so that row
    gets zero advantage: it adds no policy gradient, while its value target still trains the
    critic. Normalization runs over the credited rows. With no replacement this equals
    `advantages(ret, old_value, normalize)`.
    """
    m = np.asarray(applied_as_proposed, bool)
    adv = np.zeros(len(m), np.float32)
    if m.any():
        adv[m] = advantages(np.asarray(ret)[m], np.asarray(old_value)[m], normalize)
    return adv


def ppo_loss(
    scores: torch.Tensor,
    value: torch.Tensor,
    valid: torch.Tensor,
    action: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret: torch.Tensor,
    clip: float,
    value_coef: float,
    entropy_coef: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Clipped-surrogate PPO loss with a value term and an entropy bonus:

        L = -mean(min(r A, clip(r, 1-e, 1+e) A)) + c_v mean((V - R)^2) - c_e mean(H)

    with r = pi(a|o) / pi_old(a|o) and H the entropy over valid slots. Returns the
    loss and its terms (policy loss, value loss, entropy, clipped fraction).
    """
    logp_all = masked_log_softmax(scores, valid)
    logp = logp_all.gather(1, action[:, None]).squeeze(1)
    ratio = torch.exp(logp - old_logp)
    surr = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    pol_loss = -surr.mean()
    v_loss = ((value - ret) ** 2).mean()
    ent = masked_entropy(logp_all, valid).mean()
    loss = pol_loss + value_coef * v_loss - entropy_coef * ent
    clip_frac = ((ratio - 1).abs() > clip).float().mean()
    return loss, {
        "policy_loss": pol_loss,
        "value_loss": v_loss,
        "entropy": ent,
        "clip_frac": clip_frac,
    }


class IPPOTrainer(Trainer):
    algo = "ippo"
    config_cls = IPPOConfig

    @torch.inference_mode()
    def act(self, batch):
        sj = torch.from_numpy(batch.self_job)
        pr = torch.from_numpy(batch.peers)
        hi = torch.from_numpy(batch.history)
        ca = torch.from_numpy(batch.candidates)
        valid = torch.from_numpy(batch.valid)
        scores, value = self.net(sj, pr, hi, ca)
        logp = masked_log_softmax(scores, valid)
        choice = sample_rows(logp.exp().double().numpy(), batch.valid, self.rng)
        idx = torch.from_numpy(np.maximum(choice, 0).astype(np.int64))
        lp = logp.gather(1, idx[:, None]).squeeze(1).numpy()
        return choice, {"logp": lp, "value": value.numpy()}

    def iteration(self) -> dict[str, Any]:
        c = self.config
        ro = self.collect(self.act, include_next_obs=False)
        tr = ro.transitions
        keep = tr.proposed >= 0
        ret = returns_to_go(tr, 1.0)[keep].astype(np.float32)
        old_logp = tr.extras["logp"][keep]
        old_v = tr.extras["value"][keep]
        adv = applied_advantages(
            ret, old_v, tr.applied[keep] == tr.proposed[keep], c.normalize_advantage
        )
        obs_t = to_tensors({k: getattr(tr, k)[keep] for k in OBS_FIELDS})
        act_t = torch.from_numpy(tr.proposed[keep].astype(np.int64))
        old_logp_t = torch.from_numpy(np.ascontiguousarray(old_logp, dtype=np.float32))
        adv_t = torch.from_numpy(np.ascontiguousarray(adv, dtype=np.float32))
        ret_t = torch.from_numpy(np.ascontiguousarray(ret, dtype=np.float32))
        sj_t, pr_t, hi_t, ca_t, va_t = (
            obs_t["self_job"],
            obs_t["peers"],
            obs_t["history"],
            obs_t["candidates"],
            obs_t["valid"],
        )
        n = int(keep.sum())
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "clip_frac": []}
        for _ in range(c.epochs):
            perm = self.rng.permutation(n)
            perm_t = torch.from_numpy(perm)
            for s in range(0, n, c.minibatch_size):
                mb = perm_t[s : s + c.minibatch_size]
                scores, value = self.net(sj_t[mb], pr_t[mb], hi_t[mb], ca_t[mb])
                loss, terms = ppo_loss(
                    scores,
                    value,
                    va_t[mb],
                    act_t[mb],
                    old_logp_t[mb],
                    adv_t[mb],
                    ret_t[mb],
                    c.clip,
                    c.value_coef,
                    c.entropy_coef,
                )
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()
                self.updates += 1
                for k, v in terms.items():
                    stats[k].append(float(v.detach()))
        shares = [o["split_share"] for o in ro.outcomes]
        m = {
            "wave": self.wave,
            "episodes": self.episodes,
            "transitions": self.transitions,
            "updates": self.updates,
            "train_share": float(np.mean(shares)),
        }
        m.update({k: float(np.mean(v)) if v else None for k, v in stats.items()})
        return m


class RecurrentIPPOTrainer(IPPOTrainer):
    algo = "rippo"
    config_cls = RecurrentIPPOConfig

    def __init__(self, env_factory: EnvFactory, config: RecurrentIPPOConfig, seed: int):
        if not config.recurrent:
            raise ValueError("recurrent IPPO needs recurrent=True")
        super().__init__(env_factory, config, seed)


def train(env_factory: EnvFactory, config: IPPOConfig, seed: int, out_dir=None) -> dict:
    """Train IPPO; returns metrics and saves a checkpoint when out_dir is set."""
    return run_training(IPPOTrainer(env_factory, config, seed), out_dir)


def train_recurrent(
    env_factory: EnvFactory, config: RecurrentIPPOConfig, seed: int, out_dir=None
) -> dict:
    """Train recurrent IPPO; returns metrics and saves a checkpoint when out_dir is set."""
    return run_training(RecurrentIPPOTrainer(env_factory, config, seed), out_dir)
