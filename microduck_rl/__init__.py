"""microduck-rl: a tiny, dependency-light reinforcement learning toolkit.

It provides a tabular Q-learning agent plus small training/evaluation helpers
for discrete Gymnasium environments (FrozenLake, Taxi, CliffWalking, ...).
"""

from microduck_rl.agent import QLearningAgent
from microduck_rl.train import TrainConfig, evaluate, train

__all__ = ["QLearningAgent", "TrainConfig", "train", "evaluate"]
__version__ = "0.1.0"
