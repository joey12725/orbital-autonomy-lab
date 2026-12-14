"""Learners on the native environment (smoke tests: they run end to end; no
learning result is claimed) and on a mock whose blocks are wider than its own
narrow layout, to show every learner sizes itself from `env.shapes`."""

from pathlib import Path

import numpy as np
import pytest
import torch

from oal.env import (
    RandomValidPolicy,
    as_act_fn,
    collect_episodes,
    env_factory,
    native_available,
    obs_shapes,
)
from oal.mock_env import MockSplitEnv
from oal.ranker import DemoConfig, RankerConfig, RankerPolicy, generate_demonstrations, train_ranker
from oal.rl import (
    DDQNConfig,
    DDQNTrainer,
    IPPOConfig,
    IPPOTrainer,
    RecurrentIPPOConfig,
    RecurrentIPPOTrainer,
)
from oal.rl.networks import build_net, to_tensors

torch.set_num_threads(2)
SPLIT24 = Path(__file__).resolve().parents[2] / "scenarios" / "split24.toml"
native_only = pytest.mark.skipif(not native_available(), reason="oal_engine is not built")


def native_factory(**overrides):
    return env_factory(SPLIT24, backend="native", workers=2, overrides=overrides or None)


@native_only
def test_rollout_collector_runs_on_the_native_env():
    env = native_factory(**{"scenario.params.return_window_s": 20})(8)
    ro = collect_episodes(env, as_act_fn(RandomValidPolicy(0)), np.arange(8))
    tr = ro.transitions
    assert ro.num_transitions >= 200, ro.num_transitions
    assert len(ro.outcomes) == 8
    assert np.isfinite(tr.elapsed_s).all() and (tr.elapsed_s >= 0).all()
    assert np.all(tr.reward[~tr.done] == 0)
    assert np.all((tr.reward[tr.done] >= 0) & (tr.reward[tr.done] <= 1))
    # Random valid choices are applied as chosen unless revalidation rejects them.
    same = tr.applied == tr.proposed
    assert same.mean() > 0.9
    assert np.all((tr.applied == -1) | tr.valid[np.arange(len(tr)), np.maximum(tr.applied, 0)])


@native_only
def test_rl_trainers_take_a_wave_on_the_native_env():
    f = native_factory()
    for trainer in (
        DDQNTrainer(f, DDQNConfig(episodes_per_wave=4, learning_starts=32, batch_size=16), 0),
        IPPOTrainer(f, IPPOConfig(episodes_per_wave=4), 0),
        RecurrentIPPOTrainer(f, RecurrentIPPOConfig(episodes_per_wave=4), 0),
    ):
        m = trainer.iteration()
        assert m["transitions"] > 0 and 0.0 <= m["train_share"] <= 1.0


@native_only
def test_ranker_demonstrations_fork_the_native_env():
    cfg = DemoConfig(k_continuations=2, sample_prob=0.3, seed=1, max_samples_per_episode=2)
    ds = generate_demonstrations(native_factory(), [1, 2], cfg)
    assert len(ds) > 0
    assert ds.meta["k_effective"] == 2 and ds.meta["backend"] == "native"
    assert np.all(ds.forked <= ds.valid)
    on = ds.ontime[ds.forked]
    assert np.all((on >= 0) & (on <= 1))


# Wider than the contract layout (oal.obs/2: self 105, peers 4x27, history 8x29,
# candidates 8x18) in every block.
WIDE = {
    "keys": (3,),
    "self_job": (110,),
    "peers": (6, 30),
    "history": (10, 31),
    "candidates": (11, 20),
    "valid": (11,),
}


def test_learners_size_themselves_from_a_wider_layout():
    env = MockSplitEnv(2, shapes=WIDE)
    assert obs_shapes(env) == WIDE
    b = env.reset([1, 2])
    b.validate(env.shapes)
    assert b.self_job.shape[1:] == (110,) and b.candidates.shape[1:] == (11, 20)
    assert not b.valid[:, 8:].any(), "padding is never valid"
    for recurrent in (False, True):
        net = build_net(0, 32, recurrent, 16, feature_names=env.feature_names, shapes=env.shapes)
        scores, value = net.forward_obs(to_tensors(b.obs()))
        assert scores.shape == (len(b), 11) and value.shape == (len(b),)

    def wide_factory(n):
        return MockSplitEnv(n, shapes=WIDE)

    ddqn = DDQNTrainer(wide_factory, DDQNConfig(episodes_per_wave=2, learning_starts=8), 0)
    assert ddqn.replay.data["candidates"].shape[1:] == (11, 20)
    assert ddqn.iteration()["transitions"] > 0
    assert IPPOTrainer(wide_factory, IPPOConfig(episodes_per_wave=2), 0).iteration()
    cfg = DemoConfig(k_continuations=2, sample_prob=0.5, seed=0, max_samples_per_episode=1)
    ds = generate_demonstrations(wide_factory, [3, 4], cfg)
    assert ds.candidates.shape[1:] == (11, 20) and ds.forked.shape[1] == 11
    ens, _ = train_ranker(ds, RankerConfig(epochs=2, hidden=8, members=2), seed=0)
    choices = RankerPolicy(ens).act(b)
    assert choices.shape == (len(b),)
    assert all(c == -1 or b.valid[i, c] for i, c in enumerate(choices))
