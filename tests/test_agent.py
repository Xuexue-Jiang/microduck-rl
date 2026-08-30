import numpy as np
import pytest

from microduck_rl.agent import QLearningAgent


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        QLearningAgent(n_states=0, n_actions=2)
    with pytest.raises(ValueError):
        QLearningAgent(n_states=2, n_actions=2, learning_rate=0.0)
    with pytest.raises(ValueError):
        QLearningAgent(n_states=2, n_actions=2, discount_factor=1.5)


def test_greedy_action_is_argmax():
    agent = QLearningAgent(n_states=1, n_actions=3, seed=0)
    agent.q_table[0] = np.array([0.1, 0.9, 0.4])
    assert agent.select_action(0, greedy=True) == 1


def test_update_moves_value_toward_target():
    agent = QLearningAgent(n_states=2, n_actions=2, learning_rate=0.5, seed=0)
    # Reward 1 with a terminal transition -> target is exactly the reward.
    td = agent.update(state=0, action=1, reward=1.0, next_state=1, done=True)
    assert td == pytest.approx(1.0)
    assert agent.q_table[0, 1] == pytest.approx(0.5)


def test_update_uses_bootstrapped_next_value():
    agent = QLearningAgent(
        n_states=2, n_actions=2, learning_rate=1.0, discount_factor=0.9, seed=0
    )
    agent.q_table[1] = np.array([2.0, 5.0])
    agent.update(state=0, action=0, reward=0.0, next_state=1, done=False)
    # target = 0 + 0.9 * max(2, 5) = 4.5; lr=1 so value jumps to target.
    assert agent.q_table[0, 0] == pytest.approx(4.5)


def test_epsilon_decays_to_floor():
    agent = QLearningAgent(
        n_states=1, n_actions=1, epsilon=1.0, epsilon_min=0.1, epsilon_decay=0.5
    )
    for _ in range(100):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.1)
