"""Controlled ablation experiments for the hierarchical architecture."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import TypedDict

from agents.hierarchical_agent import HierarchicalAgent
from environment import GridWorld


class AblationResult(TypedDict):
    configuration: str
    seed: int
    success_rate: float
    mean_steps: float
    resource_collection_rate: float
    mean_return: float


ABLATIONS = (
    "full",
    "no_hierarchy",
    "no_adaptive_communication",
    "no_communication",
)


def run_configuration(
    configuration: str,
    *,
    episodes: int = 100,
    max_steps: int = 128,
    seed: int = 0,
) -> list[AblationResult]:
    if configuration not in ABLATIONS:
        raise ValueError(f"Unknown configuration: {configuration}")
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    results: list[AblationResult] = []
    for episode in range(episodes):
        env = GridWorld(max_steps=max_steps)
        state = env.reset(seed=seed + episode)
        agent = HierarchicalAgent(
            env,
            hierarchy_enabled=configuration != "no_hierarchy",
            communication_enabled=configuration not in (
                "no_hierarchy",
                "no_communication",
            ),
            adaptive_communication=configuration != "no_adaptive_communication",
        )
        total_return = 0.0
        collected_resource = False

        while True:
            action = agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            total_return += reward
            collected_resource = collected_resource or bool(
                info["collected_resource"]
            )

            if terminated or truncated:
                agent.update(state, action, reward, state, terminated)
                break

        results.append(
            {
                "configuration": configuration,
                "seed": seed,
                "success_rate": float(bool(info["success"])),
                "mean_steps": float(env.steps),
                "resource_collection_rate": float(collected_resource),
                "mean_return": total_return,
            }
        )
    return results


def summarize_configuration(rows: list[AblationResult]) -> dict[str, object]:
    if not rows:
        raise ValueError("rows must not be empty")
    return {
        "configuration": rows[0]["configuration"],
        "success_rate": mean(row["success_rate"] for row in rows),
        "mean_steps": mean(row["mean_steps"] for row in rows),
        "resource_collection_rate": mean(
            row["resource_collection_rate"] for row in rows
        ),
        "mean_return": mean(row["mean_return"] for row in rows),
    }


def run_ablation_study(
    *,
    output_dir: str | Path = "results/emergence",
    episodes: int = 100,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    max_steps: int = 128,
) -> list[dict[str, object]]:
    if episodes < 1 or not seeds:
        raise ValueError("episodes and seeds must be non-empty")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    metric_rows: list[AblationResult] = []

    for configuration in ABLATIONS:
        for seed in seeds:
            rows = run_configuration(
                configuration,
                episodes=episodes,
                max_steps=max_steps,
                seed=seed,
            )
            metric_rows.extend(rows)

    fieldnames = [
        "configuration",
        "seed",
        "success_rate",
        "mean_steps",
        "resource_collection_rate",
        "mean_return",
    ]
    with (root / "ablation_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)

    summary_rows: list[dict[str, object]] = []
    for configuration in ABLATIONS:
        seed_summaries: list[dict[str, float]] = []
        for seed in seeds:
            rows = [
                row
                for row in metric_rows
                if row["configuration"] == configuration and row["seed"] == seed
            ]
            seed_summaries.append(
                {
                    "success_rate": summarize_configuration(rows)["success_rate"],
                    "mean_steps": summarize_configuration(rows)["mean_steps"],
                }
            )

        success_rates = [row["success_rate"] for row in seed_summaries]
        mean_steps = [row["mean_steps"] for row in seed_summaries]
        summary_rows.append(
            {
                "configuration": configuration,
                "mean_success_rate": mean(success_rates),
                "success_rate_stdev": stdev(success_rates)
                if len(success_rates) > 1
                else 0.0,
                "mean_steps": mean(mean_steps),
                "steps_stdev": stdev(mean_steps)
                if len(mean_steps) > 1
                else 0.0,
            }
        )

    with (root / "ablation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "ablations": ABLATIONS,
                "seeds": list(seeds),
                "episodes_per_seed": episodes,
                "configurations": summary_rows,
                "interpretation": "Success and step metrics measure contribution; they do not alone establish emergence.",
            },
            file,
            indent=2,
        )

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("results/emergence"))
    args = parser.parse_args()

    summaries = run_ablation_study(
        output_dir=args.output_dir,
        episodes=args.episodes,
        seeds=tuple(args.seeds),
        max_steps=args.max_steps,
    )
    for summary in summaries:
        print(
            f"{summary['configuration']}: "
            f"success={summary['mean_success_rate']:.1%}, "
            f"steps={summary['mean_steps']:.1f}"
        )


if __name__ == "__main__":
    main()
