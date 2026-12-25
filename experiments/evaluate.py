"""Greedy evaluation helpers and checkpoint evaluation CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.baseline import FeatureQLearningAgent, QLearningAgent
from environment import GridWorld


def evaluate_policy(
	agent: QLearningAgent | FeatureQLearningAgent,
	*,
	episodes: int = 100,
	max_steps: int = 128,
	seed: int = 10_000,
	start: tuple[int, int] | None = None,
	resource: tuple[int, int] | None = None,
	goal: tuple[int, int] | None = None,
	obstacles: frozenset[tuple[int, int]] | None = None,
) -> list[dict[str, float | int]]:
	"""Run frozen greedy episodes and return per-episode metrics."""
	if episodes < 1:
		raise ValueError("episodes must be at least 1")
	env = GridWorld(
		max_steps=max_steps,
		start=start,
		resource=resource,
		goal=goal,
		obstacles=obstacles,
	)
	results: list[dict[str, float | int]] = []
	for episode_index in range(episodes):
		state = env.reset(seed=seed + episode_index)
		total_reward = 0.0
		collected_resource = False
		terminated = truncated = False
		while not (terminated or truncated):
			if isinstance(agent, FeatureQLearningAgent):
				action = agent.select_action(env, state, epsilon=0.0)
			else:
				action = agent.select_action(state, epsilon=0.0)
			state, reward, terminated, truncated, info = env.step(action)
			total_reward += reward
			collected_resource = collected_resource or bool(
				info["collected_resource"]
			)
		results.append(
			{
				"return": round(total_reward, 5),
				"success": int(bool(info["success"])),
				"steps": env.steps,
				"collected_resource": int(collected_resource),
			}
		)
	return results


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("checkpoint", type=Path)
	parser.add_argument("--episodes", type=int, default=100)
	parser.add_argument("--max-steps", type=int, default=128)
	parser.add_argument("--seed", type=int, default=10_000)
	args = parser.parse_args()

	agent = QLearningAgent(GridWorld(max_steps=args.max_steps))
	agent.load(args.checkpoint)
	results = evaluate_policy(
		agent, episodes=args.episodes, max_steps=args.max_steps, seed=args.seed
	)
	successes = sum(int(result["success"]) for result in results)
	average_return = sum(float(result["return"]) for result in results) / len(results)
	average_steps = sum(int(result["steps"]) for result in results) / len(results)
	print(
		f"Success rate: {successes / len(results):.1%} "
		f"({successes}/{len(results)}); mean return: {average_return:.2f}; "
		f"mean steps: {average_steps:.1f}"
	)


if __name__ == "__main__":
	main()
