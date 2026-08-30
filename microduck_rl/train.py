"""Training and evaluation loops for the tabular Q-learning agent."""

from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from microduck_rl.agent import QLearningAgent


@dataclass
class TrainConfig:
    """Hyper-parameters for a training run."""

    env_id: str = "FrozenLake-v1"
    episodes: int = 2000
    max_steps: int = 200
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999
    seed: int = 0
    log_every: int = 200
    # Extra kwargs forwarded to ``gym.make`` (e.g. ``{"is_slippery": False}``).
    env_kwargs: dict = field(default_factory=dict)


@dataclass
class TrainResult:
    """Outcome of a training run."""

    agent: QLearningAgent
    rewards: list[float]
    steps: list[int]

    @property
    def rolling_success(self) -> float:
        """Mean reward over the final 10% of episodes (a smoothed score)."""
        window = max(1, len(self.rewards) // 10)
        return float(np.mean(self.rewards[-window:]))


def _require_discrete(space: gym.Space, what: str) -> int:
    if not isinstance(space, gym.spaces.Discrete):
        raise TypeError(
            f"microduck-rl needs a Discrete {what} space, got {type(space).__name__}. "
            "Use an environment such as FrozenLake-v1, Taxi-v3 or CliffWalking-v0."
        )
    return int(space.n)


def train(config: TrainConfig, *, render: bool = False) -> TrainResult:
    """Train a Q-learning agent according to ``config`` and return the result."""
    env = gym.make(
        config.env_id,
        render_mode="human" if render else None,
        **config.env_kwargs,
    )
    n_states = _require_discrete(env.observation_space, "observation")
    n_actions = _require_discrete(env.action_space, "action")

    agent = QLearningAgent(
        n_states=n_states,
        n_actions=n_actions,
        learning_rate=config.learning_rate,
        discount_factor=config.discount_factor,
        epsilon=config.epsilon,
        epsilon_min=config.epsilon_min,
        epsilon_decay=config.epsilon_decay,
        seed=config.seed,
    )

    rewards: list[float] = []
    steps: list[int] = []
    try:
        for episode in range(config.episodes):
            state, _ = env.reset(seed=config.seed + episode)
            total_reward = 0.0
            step = 0
            while step < config.max_steps:
                step += 1
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                agent.update(state, action, float(reward), next_state, terminated)
                state = next_state
                total_reward += float(reward)
                if terminated or truncated:
                    break
            agent.decay_epsilon()
            rewards.append(total_reward)
            steps.append(step)
            if config.log_every and (episode + 1) % config.log_every == 0:
                window = rewards[-config.log_every :]
                print(
                    f"episode {episode + 1:>5}/{config.episodes} | "
                    f"avg_reward={np.mean(window):.3f} | "
                    f"epsilon={agent.epsilon:.3f}"
                )
    finally:
        env.close()

    return TrainResult(agent=agent, rewards=rewards, steps=steps)


def evaluate(
    agent: QLearningAgent,
    env_id: str,
    *,
    episodes: int = 100,
    max_steps: int = 200,
    seed: int = 1000,
    render: bool = False,
    env_kwargs: dict | None = None,
) -> dict[str, float]:
    """Run greedy rollouts and return aggregate metrics."""
    env = gym.make(
        env_id,
        render_mode="human" if render else None,
        **(env_kwargs or {}),
    )
    rewards: list[float] = []
    lengths: list[int] = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            step = 0
            while step < max_steps:
                step += 1
                action = agent.select_action(state, greedy=True)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                if terminated or truncated:
                    break
            rewards.append(total_reward)
            lengths.append(step)
    finally:
        env.close()

    return {
        "episodes": float(episodes),
        "mean_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean([r > 0 for r in rewards])),
        "mean_length": float(np.mean(lengths)),
    }
