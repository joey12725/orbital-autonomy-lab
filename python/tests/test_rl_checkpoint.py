"""Checkpoint save/load restores model, optimizer and RNG state exactly."""

import numpy as np
import pytest
import torch

from oal.env import env_factory
from oal.rl import (
    DDQNConfig,
    DDQNTrainer,
    IPPOConfig,
    IPPOTrainer,
    RecurrentIPPOConfig,
    RecurrentIPPOTrainer,
    load_policy,
)

torch.set_num_threads(2)

CASES = [
    (
        DDQNTrainer,
        DDQNConfig(
            episodes_per_wave=4,
            learning_starts=40,
            updates_per_wave=6,
            target_update_every=4,
            batch_size=32,
            max_episodes=100,
        ),
    ),
    (IPPOTrainer, IPPOConfig(episodes_per_wave=4, minibatch_size=64, max_episodes=100)),
    (
        RecurrentIPPOTrainer,
        RecurrentIPPOConfig(episodes_per_wave=4, minibatch_size=64, epochs=2, max_episodes=100),
    ),
]


@pytest.mark.parametrize("trainer_cls,cfg", CASES, ids=["ddqn", "ippo", "rippo"])
def test_resume_reproduces_next_update(tmp_path, trainer_cls, cfg):
    f = env_factory(backend="mock")
    a = trainer_cls(f, cfg, seed=3)
    for _ in range(2):
        a.iteration()
    path = tmp_path / "ckpt.pt"
    a.save(path)
    m_a = a.iteration()

    b = trainer_cls.from_checkpoint(path, f)
    m_b = b.iteration()
    assert b.updates > 0 and m_b["updates"] == m_a["updates"]
    assert m_a == m_b
    for (na, pa), (nb, pb) in zip(a.net.state_dict().items(), b.net.state_dict().items()):
        assert na == nb and torch.equal(pa, pb), na
    sa, sb = a.opt.state_dict()["state"], b.opt.state_dict()["state"]
    for k in sa:
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(sa[k][name], sb[k][name])
    assert a.rng.bit_generator.state == b.rng.bit_generator.state
    if trainer_cls is DDQNTrainer:
        for k, v in a.target.state_dict().items():
            assert torch.equal(v, b.target.state_dict()[k])
        assert a.replay.size == b.replay.size


def test_load_policy_matches_trainer(tmp_path):
    f = env_factory(backend="mock")
    t = IPPOTrainer(f, IPPOConfig(episodes_per_wave=4), seed=1)
    t.iteration()
    t.save(tmp_path / "p.pt")
    pol = load_policy(tmp_path / "p.pt")
    env = f(4)
    b = env.reset(np.arange(4))
    assert np.array_equal(pol.act(b), t.policy().act(b))
    assert pol.name == "ippo"
