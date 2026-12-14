"""Learning-signal smoke tests on the mock.

Each learner, trained for a small fixed budget with a fixed seed, must beat a
uniformly random valid policy on the same 128 evaluation seeds (paired, whole
seeds). This only checks that gradients flow in the right direction through the
collector, credit assignment and update. The mock is a test double: these
numbers are not results.
"""

import numpy as np
import pytest
import torch

from oal.env import RandomValidPolicy, env_factory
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


@pytest.fixture(scope="module")
def random_rows():
    return evaluate(RandomValidPolicy(0), env_factory(backend="mock"), EVAL_SEEDS, 32)


@pytest.mark.parametrize(
    "trainer_cls,cfg",
    [
        (DDQNTrainer, DDQNConfig(max_episodes=1024, threads=2)),
        (IPPOTrainer, IPPOConfig(max_episodes=1024, threads=2)),
        (RecurrentIPPOTrainer, RecurrentIPPOConfig(max_episodes=1024, threads=2)),
    ],
    ids=["ddqn", "ippo", "rippo"],
)
def test_learner_beats_random(trainer_cls, cfg, random_rows):
    f = env_factory(backend="mock")
    trainer = trainer_cls(f, cfg, seed=0)
    metrics = run_training(trainer)
    assert metrics["episodes"] == 1024
    assert metrics["transitions"] == trainer.transitions > 1024
    rows = evaluate(trainer.policy(), f, EVAL_SEEDS, 32)
    diff = paired_differences(rows, random_rows)
    assert diff["mean"] > 0.015, diff
    assert diff["ci95_low"] > 0.0, diff
    assert np.isfinite([h["train_share"] for h in metrics["history"]]).all()
