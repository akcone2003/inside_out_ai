"""Train and evaluate the reproducible tabular baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable, Mapping, TypedDict

from agents.baseline import FeatureQLearningAgent, QLearningAgent
from environment import LAYOUTS, GridWorld
from modules.episodic_memory import EpisodicMemory
from modules.working_memory import WorkingMemory
from modules.world_model import WorldModel
from modules.intrinsic_motivation import IntrinsicMotivation
from experiments.evaluate import evaluate_policy

DEFAULT_CONFIG = {
	"episodes": 3000,
	"evaluation_episodes": 100,
	"seeds": [0, 1, 2, 3, 4],
	"learning_rate": 0.1,
	"discount_factor": 0.95,
	"epsilon_start": 1.0,
	"epsilon_min": 0.05,
	"epsilon_decay": 0.995,
	"max_steps": 128,
	"intrinsic_weight": 0.0,
}


class SeedSummary(TypedDict):
	seed: int
	success_rate: float
	mean_return: float
	mean_steps: float
	world_model_mean_error: float
	world_model_visited_state_actions: int


TrainingEpisodeRow = TypedDict(
	"TrainingEpisodeRow",
	{
		"seed": int,
		"episode": int,
		"return": float,
		"success": int,
		"steps": int,
		"collected_resource": int,
		"epsilon": float,
		"layout": str,
	},
)


class TrainingSummary(TypedDict):
	seeds: list[SeedSummary]
	mean_success_rate: float
	success_rate_stdev: float


def _write_csv(
	path: Path,
	fieldnames: list[str],
	rows: Iterable[Mapping[str, object]],
) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.DictWriter(file, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def _write_learning_curve_svg(
	path: Path, rows: list[TrainingEpisodeRow], window: int = 50
) -> None:
	"""Write a rolling-return plot as SVG without requiring plotting packages."""
	width, height = 900, 520
	left, right, top, bottom = 75, 25, 45, 70
	plot_width = width - left - right
	plot_height = height - top - bottom
	grouped: dict[int, list[TrainingEpisodeRow]] = {}
	for row in rows:
		grouped.setdefault(row["seed"], []).append(row)

	curves: dict[int, list[float]] = {}
	for seed, episodes in grouped.items():
		episodes.sort(key=lambda row: row["episode"])
		returns = [row["return"] for row in episodes]
		curves[seed] = [
			mean(returns[max(0, index - window + 1) : index + 1])
			for index in range(len(returns))
		]

	all_values = [value for curve in curves.values() for value in curve]
	low, high = min(all_values), max(all_values)
	if high == low:
		high = low + 1.0
	max_episodes = max(len(curve) for curve in curves.values())
	colors = ("#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#0891b2")

	def x_position(index: int) -> float:
		return left + (index / max(1, max_episodes - 1)) * plot_width

	def y_position(value: float) -> float:
		return top + ((high - value) / (high - low)) * plot_height

	svg = [
		f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
		'<rect width="100%" height="100%" fill="white"/>',
		'<text x="450" y="27" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold">Q-learning training returns</text>',
	]
	for tick in range(5):
		value = low + (high - low) * tick / 4
		y = y_position(value)
		svg.append(
			f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>'
		)
		svg.append(
			f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.1f}</text>'
		)
	svg.extend(
		[
			f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#374151"/>',
			f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#374151"/>',
			f'<text x="{left + plot_width/2:.1f}" y="{height-20}" text-anchor="middle" font-family="sans-serif" font-size="13">Episode</text>',
			f'<text x="18" y="{top + plot_height/2:.1f}" text-anchor="middle" transform="rotate(-90 18 {top + plot_height/2:.1f})" font-family="sans-serif" font-size="13">Return (rolling mean, {window} episodes)</text>',
		]
	)
	for curve_index, (seed, values) in enumerate(sorted(curves.items())):
		points = " ".join(
			f"{x_position(index):.1f},{y_position(value):.1f}"
			for index, value in enumerate(values)
		)
		color = colors[curve_index % len(colors)]
		svg.append(
			f'<polyline fill="none" stroke="{color}" stroke-width="1.7" points="{points}"/>'
		)
		legend_y = top + 18 * curve_index
		svg.append(
			f'<line x1="{width-125}" y1="{legend_y}" x2="{width-105}" y2="{legend_y}" stroke="{color}" stroke-width="2"/>'
		)
		svg.append(
			f'<text x="{width-100}" y="{legend_y+4}" font-family="sans-serif" font-size="12">seed {seed}</text>'
		)
	svg.append("</svg>")
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text("\n".join(svg), encoding="utf-8")


def train_experiment(
	*,
	output_dir: str | Path = "results",
	episodes: int = 3000,
	evaluation_episodes: int = 100,
	seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
	learning_rate: float = 0.1,
	discount_factor: float = 0.95,
	epsilon_start: float = 1.0,
	epsilon_min: float = 0.05,
	epsilon_decay: float = 0.995,
	max_steps: int = 128,
	intrinsic_weight: float = 0.0,
	training_layouts: tuple[str, ...] = ("original",),
	agent_type: str = "tabular",
) -> TrainingSummary:
	"""Train one policy per seed, save checkpoints, and evaluate greedily."""
	if episodes < 1 or evaluation_episodes < 1 or not seeds:
		raise ValueError("episodes, evaluation_episodes, and seeds must be non-empty")
	if not 0.0 <= epsilon_min <= epsilon_start <= 1.0:
		raise ValueError("epsilon values must satisfy 0 <= min <= start <= 1")
	if not 0.0 < epsilon_decay <= 1.0:
		raise ValueError("epsilon_decay must be in (0, 1]")
	if intrinsic_weight < 0.0:
		raise ValueError("intrinsic_weight must be non-negative")
	unknown_layouts = set(training_layouts) - set(LAYOUTS)
	if unknown_layouts:
		raise ValueError(f"unknown training layouts: {sorted(unknown_layouts)}")
	if not training_layouts:
		raise ValueError("training_layouts must be non-empty")
	if agent_type not in ("tabular", "feature"):
		raise ValueError("agent_type must be 'tabular' or 'feature'")

	root = Path(output_dir)
	metrics_dir = root / "metrics"
	checkpoints_dir = root / "checkpoints"
	config = {
		"episodes": episodes,
		"evaluation_episodes": evaluation_episodes,
		"seeds": list(seeds),
		"learning_rate": learning_rate,
		"discount_factor": discount_factor,
		"epsilon_start": epsilon_start,
		"epsilon_min": epsilon_min,
		"epsilon_decay": epsilon_decay,
		"max_steps": max_steps,
		"working_memory_capacity": 8,
		"episodic_memory_capacity": 5000,
		"world_model": "tabular",
		"intrinsic_weight": intrinsic_weight,
		"training_layouts": list(training_layouts),
		"agent_type": agent_type,
		"environment": {
			"rows": GridWorld.ROWS,
			"columns": GridWorld.COLUMNS,
			"start": GridWorld.START,
			"resource": GridWorld.RESOURCE,
			"goal": GridWorld.GOAL,
			"obstacles": sorted(GridWorld.OBSTACLES),
			"step_reward": GridWorld.STEP_REWARD,
			"resource_reward": GridWorld.RESOURCE_REWARD,
			"goal_reward": GridWorld.GOAL_REWARD,
		},
	}
	root.mkdir(parents=True, exist_ok=True)
	with (root / "config.json").open("w", encoding="utf-8") as file:
		json.dump(config, file, indent=2)

	training_rows: list[TrainingEpisodeRow] = []
	evaluation_rows: list[dict[str, object]] = []
	seed_summaries: list[SeedSummary] = []

	for seed in seeds:
		env = GridWorld(max_steps=max_steps)
		working_memory = WorkingMemory(capacity=8)
		episodic_memory = EpisodicMemory(capacity=5000, seed=seed)
		world_model = WorldModel()
		intrinsic_motivation = IntrinsicMotivation()
		agent: FeatureQLearningAgent | QLearningAgent
		if agent_type == "feature":
			agent = FeatureQLearningAgent(
				env,
				learning_rate=learning_rate,
				discount_factor=discount_factor,
				seed=seed,
			)
		else:
			agent = QLearningAgent(
				env,
				learning_rate=learning_rate,
				discount_factor=discount_factor,
				seed=seed,
				working_memory=working_memory,
				episodic_memory=episodic_memory,
				world_model=world_model,
				intrinsic_motivation=intrinsic_motivation,
			)
		epsilon = epsilon_start
		world_model_errors: list[float] = []

		for episode in range(episodes):
			layout_name = training_layouts[episode % len(training_layouts)]
			layout = LAYOUTS[layout_name]
			env = GridWorld(
				max_steps=max_steps,
				start=layout["start"],
				resource=layout["resource"],
				goal=layout["goal"],
				obstacles=layout["obstacles"],
			)
			state = env.reset()
			total_reward = 0.0
			collected_resource = False
			terminated = truncated = False
			while not (terminated or truncated):
				if isinstance(agent, FeatureQLearningAgent):
					action = agent.select_action(env, state, epsilon)
				else:
					action = agent.select_action(state, epsilon)
				next_state, reward, terminated, truncated, info = env.step(action)
				world_model_error = 0.0
				if world_model is not None:
					world_model_error = world_model.observe(
						state,
						action,
						next_state,
						reward,
						terminated,
					)
				intrinsic_reward = 0.0
				if intrinsic_motivation is not None:
					intrinsic_reward = intrinsic_motivation.compute(
						state,
						action,
						world_model_error,
					)
				combined_reward = reward + intrinsic_weight * intrinsic_reward
				if isinstance(agent, FeatureQLearningAgent):
					old_value = agent.values(env, state)[action]
					updated_value = agent.update(
						env,
						state,
						action,
						combined_reward,
						env,
						next_state,
						terminated,
					)
				else:
					old_value = agent.values(state)[action]
					updated_value = agent.update(
						state, action, combined_reward, next_state, terminated
					)
				prediction_error = updated_value - old_value
				world_model_errors.append(world_model_error)
				agent.record_transition(
					state,
					action,
					next_state,
					reward,
					terminated,
					prediction_error,
				)
				state = next_state
				total_reward += reward
				collected_resource = collected_resource or bool(
					info["collected_resource"]
				)

			training_rows.append(
				{
					"seed": seed,
					"episode": episode + 1,
					"return": round(total_reward, 5),
					"success": int(bool(info["success"])),
					"steps": env.steps,
					"collected_resource": int(collected_resource),
					"epsilon": round(epsilon, 6),
					"layout": layout_name,
				}
			)
			epsilon = max(epsilon_min, epsilon * epsilon_decay)

		checkpoint = checkpoints_dir / f"q_table_seed_{seed}.json"
		agent.save(checkpoint)
		rows = evaluate_policy(
			agent,
			episodes=evaluation_episodes,
			max_steps=max_steps,
			seed=seed + 10_000,
		)
		for episode_number, row in enumerate(rows, start=1):
			evaluation_rows.append({"seed": seed, "episode": episode_number, **row})

		returns = [float(row["return"]) for row in rows]
		successes = [int(row["success"]) for row in rows]
		steps = [int(row["steps"]) for row in rows]
		seed_summaries.append(
			{
				"seed": seed,
				"success_rate": mean(successes),
				"mean_return": mean(returns),
				"mean_steps": mean(steps),
				"world_model_mean_error": mean(world_model_errors),
				"world_model_visited_state_actions": len(world_model),
			}
		)

	_write_csv(
		metrics_dir / "training_metrics.csv",
		["seed", "episode", "return", "success", "steps", "collected_resource", "epsilon", "layout"],
		training_rows,
	)
	_write_csv(
		metrics_dir / "evaluation_metrics.csv",
		["seed", "episode", "return", "success", "steps", "collected_resource"],
		evaluation_rows,
	)
	_write_learning_curve_svg(root / "figures" / "learning_curve.svg", training_rows)
	success_rates = [float(row["success_rate"]) for row in seed_summaries]
	summary: TrainingSummary = {
		"seeds": seed_summaries,
		"mean_success_rate": mean(success_rates),
		"success_rate_stdev": stdev(success_rates) if len(success_rates) > 1 else 0.0,
	}
	with (metrics_dir / "evaluation_summary.json").open("w", encoding="utf-8") as file:
		json.dump(summary, file, indent=2)
	return summary


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--episodes", type=int, default=DEFAULT_CONFIG["episodes"])
	parser.add_argument(
		"--evaluation-episodes",
		type=int,
		default=DEFAULT_CONFIG["evaluation_episodes"],
	)
	parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_CONFIG["seeds"])
	parser.add_argument("--output-dir", type=Path, default=Path("results"))
	parser.add_argument("--max-steps", type=int, default=DEFAULT_CONFIG["max_steps"])
	parser.add_argument("--intrinsic-weight", type=float, default=DEFAULT_CONFIG["intrinsic_weight"])
	parser.add_argument("--agent-type", choices=("tabular", "feature"), default="tabular")
	parser.add_argument(
		"--training-layouts",
		nargs="+",
		choices=tuple(LAYOUTS),
		default=["original"],
	)
	args = parser.parse_args()
	summary = train_experiment(
		output_dir=args.output_dir,
		episodes=args.episodes,
		evaluation_episodes=args.evaluation_episodes,
		seeds=tuple(args.seeds),
		max_steps=args.max_steps,
		intrinsic_weight=args.intrinsic_weight,
		training_layouts=tuple(args.training_layouts),
		agent_type=args.agent_type,
	)
	print(f"Evaluation mean success rate: {summary['mean_success_rate']:.1%}")
	for result in summary["seeds"]:
		print(
			f"Seed {result['seed']}: success={result['success_rate']:.1%}, "
			f"mean return={result['mean_return']:.2f}, "
			f"mean steps={result['mean_steps']:.1f}"
		)


if __name__ == "__main__":
	main()
