"""Tabular Q-learning agent for discrete observation/action spaces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QLearningAgent:
    """A tabular Q-learning agent with epsilon-greedy exploration.

    The agent keeps a ``(n_states, n_actions)`` table of action values and
    updates it with the standard Q-learning rule::

        Q(s, a) <- Q(s, a) + alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

    Exploration uses an epsilon that decays geometrically toward ``epsilon_min``.
    """

    n_states: int
    n_actions: int
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.n_states <= 0 or self.n_actions <= 0:
            raise ValueError("n_states and n_actions must be positive")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        self._rng = np.random.default_rng(self.seed)
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=np.float64)

    def select_action(self, state: int, *, greedy: bool = False) -> int:
        """Return an action for ``state`` using epsilon-greedy selection.

        When ``greedy`` is True, exploration is disabled (used at evaluation).
        Ties among best actions are broken uniformly at random so the agent does
        not get stuck always picking action 0 before it has learned anything.
        """
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(self.n_actions))
        row = self.q_table[state]
        best = np.flatnonzero(row == row.max())
        return int(self._rng.choice(best))

    def update(
        self, state: int, action: int, reward: float, next_state: int, done: bool
    ) -> float:
        """Apply the Q-learning update and return the TD error."""
        best_next = 0.0 if done else float(self.q_table[next_state].max())
        target = reward + self.discount_factor * best_next
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        """Decay exploration toward ``epsilon_min``."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
