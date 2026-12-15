"""Learning-signal smoke tests on the mock.

Each learner is trained for a small fixed budget and compared, paired on the same
128 evaluation seeds (whole seeds), with the same network at initialization, with
a uniformly random valid policy and with the engine rule.

An untrained network can already beat random by chance (seed 0 does), so a
"beats random" check alone passes with no learning at all. The trainer seeds
used here are ones whose untrained policy is clearly worse than random, which
the test asserts first (re-chosen when the mock moved to the oal.obs/2 layout:
seeds 2 and 5 no longer start clearly worse than random for every learner);
passing then requires a large paired gain over the initial weights, so a learner that never updates (lr = 0, detached gradients,
a replay that never samples) fails. The algorithm details are pinned down
separately in test_rl_losses.py. The mock is a test double: these numbers are
not results.
"""

import numpy as np
import pytest
import torch

from oal.env import AbstainPolicy, RandomValidPolicy, env_factory
from oal.rl import (
    DDQNConfig,
    DDQNTrainer,
    IPPOConfig,
    IPPOTrainer,
    RecurrentIPPOConfig,
    RecurrentIPPOTrainer,
    run_training,
)
from oal.train.evaluate import evaluate, paired_differences

torch.set_num_threads(2)
EVAL_SEEDS = list(range(1000, 1128))
TRAINER_SEEDS = (4, 15)


@pytest.fixture(scope="module")
def baselines():
    f = env_factory(backend="mock")
    return {
        "random": evaluate(RandomValidPolicy(0), f, EVAL_SEEDS, 32),
        "rule": evaluate(AbstainPolicy(), f, EVAL_SEEDS, 32),
    }


@pytest.mark.parametrize("seed", TRAINER_SEEDS)
@pytest.mark.parametrize(
    "trainer_cls,cfg",
    [
        (DDQNTrainer, DDQNConfig(max_episodes=1024, threads=2)),
        (IPPOTrainer, IPPOConfig(max_episodes=1024, threads=2)),
        (RecurrentIPPOTrainer, RecurrentIPPOConfig(max_episodes=1024, threads=2)),
    ],
    ids=["ddqn", "ippo", "rippo"],
)
def test_learner_improves_on_its_initial_policy(trainer_cls, cfg, seed, baselines):
    f = env_factory(backend="mock")
    trainer = trainer_cls(f, cfg, seed=seed)
    initial = evaluate(trainer.policy(), f, EVAL_SEEDS, 32)
    start = paired_differences(initial, baselines["random"])
    assert start["mean"] < -0.1, f"precondition: the untrained policy must be bad, {start}"

    metrics = run_training(trainer)
    assert metrics["episodes"] == 1024
    assert metrics["transitions"] == trainer.transitions > 1024
    assert np.isfinite([h["train_share"] for h in metrics["history"]]).all()
    rows = evaluate(trainer.policy(), f, EVAL_SEEDS, 32)

    gain = paired_differences(rows, initial)
    assert gain["mean"] > 0.2 and gain["ci95_low"] > 0.0, gain
    vs_random = paired_differences(rows, baselines["random"])
    assert vs_random["mean"] > 0.015 and vs_random["ci95_low"] > 0.0, vs_random
    vs_rule = paired_differences(rows, baselines["rule"])
    assert vs_rule["mean"] > -0.05, vs_rule
