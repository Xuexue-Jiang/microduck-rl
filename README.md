# microduck-rl

A tiny, dependency-light reinforcement learning toolkit. It implements a
**tabular Q-learning** agent and small training/evaluation helpers for discrete
[Gymnasium](https://gymnasium.farama.org/) environments such as `FrozenLake-v1`,
`Taxi-v3`, and `CliffWalking-v0`.

The goal is to be small enough to read in one sitting while still training an
agent that actually solves its environment.

## Requirements

- Python >= 3.10

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'   # runtime deps + pytest/ruff
```

Only runtime dependencies (`gymnasium`, `numpy`) are also listed in
`requirements.txt` if you prefer `pip install -r requirements.txt`.

## Usage

Train an agent and print greedy-evaluation metrics:

```bash
python -m microduck_rl train --env FrozenLake-v1 --episodes 2000 --save q.npy
```

Evaluate a saved Q-table:

```bash
python -m microduck_rl eval --env FrozenLake-v1 --load q.npy
```

`FrozenLake-v1` defaults to the deterministic (`--no-slippery`) variant; pass
`--slippery` for the stochastic version.

### Library API

```python
from microduck_rl import TrainConfig, train, evaluate

result = train(TrainConfig(env_id="FrozenLake-v1", episodes=2000,
                           env_kwargs={"is_slippery": False}))
print(evaluate(result.agent, "FrozenLake-v1", env_kwargs={"is_slippery": False}))
```

## Development

```bash
ruff check .     # lint
pytest           # run the test suite
```

## Project layout

```
microduck_rl/
  agent.py    # tabular Q-learning agent (epsilon-greedy, TD update)
  train.py    # training loop, evaluation, TrainConfig
  cli.py      # `python -m microduck_rl train|eval`
tests/        # unit + integration tests
```
