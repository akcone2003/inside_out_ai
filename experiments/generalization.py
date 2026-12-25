"""Evaluate trained policies on held-out grid layouts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from agents.baseline import FeatureQLearningAgent, QLearningAgent
from environment import LAYOUTS, GridWorld
from experiments.evaluate import evaluate_policy


def run_generalization(
    checkpoint: str | Path,
    *,
    output_dir: str | Path = "results/generalization",
    episodes: int = 100,
    max_steps: int = 128,
    agent_type: str = "tabular",
) -> dict[str, object]:
    if episodes < 1:
        raise ValueError("episodes must be at least 1")

    checkpoint = Path(checkpoint)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    if agent_type not in ("tabular", "feature"):
        raise ValueError("agent_type must be 'tabular' or 'feature'")
    agent = (
        FeatureQLearningAgent(GridWorld(max_steps=max_steps))
        if agent_type == "feature"
        else QLearningAgent(GridWorld(max_steps=max_steps))
    )
    agent.load(checkpoint)

    layout_rows: list[dict[str, object]] = []
    layout_summaries: list[dict[str, object]] = []

    for layout_index, (layout_name, layout) in enumerate(LAYOUTS.items(), start=1):
        rows = evaluate_policy(
            agent,
            episodes=episodes,
            max_steps=max_steps,
            seed=20_000 + layout_index,
            start=layout["start"],
            resource=layout["resource"],
            goal=layout["goal"],
            obstacles=layout["obstacles"],
        )
        for episode, row in enumerate(rows, start=1):
            layout_rows.append(
                {
                    "layout": layout_name,
                    "episode": episode,
                    **row,
                }
            )

        successes = [float(row["success"]) for row in rows]
        steps = [float(row["steps"]) for row in rows]
        layout_summaries.append(
            {
                "layout": layout_name,
                "success_rate": mean(successes),
                "success_rate_stdev": stdev(successes)
                if len(successes) > 1
                else 0.0,
                "mean_steps": mean(steps),
                "steps_stdev": stdev(steps) if len(steps) > 1 else 0.0,
            }
        )

    fieldnames = [
        "layout",
        "episode",
        "return",
        "success",
        "steps",
        "collected_resource",
    ]
    with (root / "generalization_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(layout_rows)

    summary = {
        "checkpoint": str(checkpoint),
        "agent_type": agent_type,
        "episodes_per_layout": episodes,
        "layouts": layout_summaries,
    }
    with (root / "generalization_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--agent-type", choices=("tabular", "feature"), default="tabular")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/generalization"),
    )
    args = parser.parse_args()

    summary = run_generalization(
        args.checkpoint,
        output_dir=args.output_dir,
        episodes=args.episodes,
        max_steps=args.max_steps,
        agent_type=args.agent_type,
    )
    for layout in summary["layouts"]:
        print(
            f"{layout['layout']}: "
            f"success={layout['success_rate']:.1%}, "
            f"steps={layout['mean_steps']:.1f}"
        )


if __name__ == "__main__":
    main()
