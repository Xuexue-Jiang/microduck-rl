from microduck_rl.train import TrainConfig, evaluate, train


def test_learns_deterministic_frozenlake():
    """A short run on non-slippery FrozenLake should reliably reach the goal."""
    config = TrainConfig(
        env_id="FrozenLake-v1",
        episodes=1500,
        seed=0,
        env_kwargs={"is_slippery": False},
    )
    result = train(config)
    metrics = evaluate(
        result.agent, config.env_id, episodes=50, env_kwargs=config.env_kwargs
    )
    assert metrics["success_rate"] == 1.0
