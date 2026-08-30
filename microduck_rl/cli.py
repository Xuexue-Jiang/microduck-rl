"""Command line interface for microduck-rl.

Examples
--------
    python -m microduck_rl train --env FrozenLake-v1 --episodes 2000
    python -m microduck_rl train --env Taxi-v3 --episodes 5000 --save q.npy
    python -m microduck_rl eval --env FrozenLake-v1 --load q.npy
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from microduck_rl.agent import QLearningAgent
from microduck_rl.train import TrainConfig, evaluate, train


def _add_common_env_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", default="FrozenLake-v1", help="Gymnasium env id")
    parser.add_argument(
        "--slippery",
        dest="slippery",
        action="store_true",
        help="For FrozenLake: enable stochastic (slippery) transitions",
    )
    parser.add_argument(
        "--no-slippery",
        dest="slippery",
        action="store_false",
        help="For FrozenLake: disable slippery transitions (default)",
    )
    parser.set_defaults(slippery=False)


def _frozenlake_kwargs(env_id: str, slippery: bool) -> dict:
    return {"is_slippery": slippery} if env_id.startswith("FrozenLake") else {}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="microduck_rl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Train a Q-learning agent")
    _add_common_env_args(t)
    t.add_argument("--episodes", type=int, default=2000)
    t.add_argument("--max-steps", type=int, default=200)
    t.add_argument("--lr", type=float, default=0.1, dest="learning_rate")
    t.add_argument("--gamma", type=float, default=0.99, dest="discount_factor")
    t.add_argument("--epsilon", type=float, default=1.0)
    t.add_argument("--epsilon-min", type=float, default=0.05)
    t.add_argument("--epsilon-decay", type=float, default=0.999)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-episodes", type=int, default=100)
    t.add_argument("--save", default=None, help="Path to save the Q-table (.npy)")

    e = sub.add_parser("eval", help="Evaluate a saved Q-table")
    _add_common_env_args(e)
    e.add_argument("--load", required=True, help="Path to a saved Q-table (.npy)")
    e.add_argument("--eval-episodes", type=int, default=100)
    e.add_argument("--max-steps", type=int, default=200)
    e.add_argument("--seed", type=int, default=1000)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    env_kwargs = _frozenlake_kwargs(args.env, args.slippery)

    if args.command == "train":
        config = TrainConfig(
            env_id=args.env,
            episodes=args.episodes,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            discount_factor=args.discount_factor,
            epsilon=args.epsilon,
            epsilon_min=args.epsilon_min,
            epsilon_decay=args.epsilon_decay,
            seed=args.seed,
            env_kwargs=env_kwargs,
        )
        result = train(config)
        metrics = evaluate(
            result.agent,
            args.env,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            env_kwargs=env_kwargs,
        )
        print("training complete:")
        print(f"  rolling_success (train) = {result.rolling_success:.3f}")
        print("evaluation (greedy):")
        print(json.dumps(metrics, indent=2))
        if args.save:
            np.save(args.save, result.agent.q_table)
            print(f"saved Q-table -> {args.save}")
        return 0

    if args.command == "eval":
        q_table = np.load(args.load)
        agent = QLearningAgent(n_states=q_table.shape[0], n_actions=q_table.shape[1])
        agent.q_table = q_table
        metrics = evaluate(
            agent,
            args.env,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            env_kwargs=env_kwargs,
        )
        print(json.dumps(metrics, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
