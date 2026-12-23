"""Tabular Q-learning baseline for :class:`environment.GridWorld`."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TypeAlias

from environment import GridWorld, State

QTable: TypeAlias = list[list[list[list[float]]]]


class QLearningAgent:
	"""A small, reproducible tabular Q-learning agent."""

	def __init__(
		self,
		env: GridWorld,
		*,
		learning_rate: float = 0.1,
		discount_factor: float = 0.95,
		seed: int = 0,
	) -> None:
		if not 0.0 < learning_rate <= 1.0:
			raise ValueError("learning_rate must be in (0, 1]")
		if not 0.0 <= discount_factor <= 1.0:
			raise ValueError("discount_factor must be in [0, 1]")

		rows, columns, resource_states = env.state_shape
		self.action_count = env.action_count
		self.learning_rate = learning_rate
		self.discount_factor = discount_factor
		self.rng = random.Random(seed)
		self.q_table: QTable = [
			[
				[[0.0 for _ in range(self.action_count)] for _ in range(resource_states)]
				for _ in range(columns)
			]
			for _ in range(rows)
		]

	def values(self, state: State) -> list[float]:
		row, column, has_resource = state
		return self.q_table[row][column][has_resource]

	def select_action(self, state: State, epsilon: float = 0.0) -> int:
		"""Choose epsilon-greedily, randomizing ties among greedy actions."""
		if not 0.0 <= epsilon <= 1.0:
			raise ValueError("epsilon must be in [0, 1]")
		if self.rng.random() < epsilon:
			return self.rng.randrange(self.action_count)

		action_values = self.values(state)
		best_value = max(action_values)
		best_actions = [
			action for action, value in enumerate(action_values) if value == best_value
		]
		return self.rng.choice(best_actions)

	def update(
		self,
		state: State,
		action: int,
		reward: float,
		next_state: State,
		terminated: bool,
	) -> float:
		"""Apply one Q-learning update; time-limit truncations still bootstrap."""
		current_value = self.values(state)[action]
		future_value = 0.0 if terminated else max(self.values(next_state))
		target = reward + self.discount_factor * future_value
		updated_value = current_value + self.learning_rate * (target - current_value)
		row, column, has_resource = state
		self.q_table[row][column][has_resource][action] = updated_value
		return updated_value

	def save(self, path: str | Path) -> None:
		"""Persist the learned table as JSON for this small baseline."""
		destination = Path(path)
		destination.parent.mkdir(parents=True, exist_ok=True)
		with destination.open("w", encoding="utf-8") as file:
			json.dump(self.q_table, file)

	def load(self, path: str | Path) -> None:
		"""Load a previously saved Q-table, validating its dimensions."""
		with Path(path).open(encoding="utf-8") as file:
			table = json.load(file)
		expected = (len(self.q_table), len(self.q_table[0]), 2, self.action_count)
		actual = (
			len(table),
			len(table[0]) if table else 0,
			len(table[0][0]) if table and table[0] else 0,
			len(table[0][0][0]) if table and table[0] and table[0][0] else 0,
		)
		if actual != expected:
			raise ValueError(f"Q-table has dimensions {actual}; expected {expected}")
		self.q_table = table
