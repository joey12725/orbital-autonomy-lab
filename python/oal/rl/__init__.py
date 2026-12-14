"""Conventional RL baselines: Independent Double DQN, IPPO and recurrent IPPO.

All three share one candidate-scoring network across homogeneous nodes, keep
each node's observation and recurrent state separate, and learn only from the
episode return computed after the episode ends.
"""

from oal.rl.common import RLPolicy, TrainConfig, Trainer, load_policy, run_training
from oal.rl.ddqn import DDQNConfig, DDQNTrainer
from oal.rl.ippo import IPPOConfig, IPPOTrainer, RecurrentIPPOConfig, RecurrentIPPOTrainer

TRAINERS: dict[str, type[Trainer]] = {
    "ddqn": DDQNTrainer,
    "ippo": IPPOTrainer,
    "rippo": RecurrentIPPOTrainer,
}

__all__ = [
    "TRAINERS",
    "DDQNConfig",
    "DDQNTrainer",
    "IPPOConfig",
    "IPPOTrainer",
    "RLPolicy",
    "RecurrentIPPOConfig",
    "RecurrentIPPOTrainer",
    "TrainConfig",
    "Trainer",
    "load_policy",
    "run_training",
]
