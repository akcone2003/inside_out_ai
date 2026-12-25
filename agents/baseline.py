"""Tabular Q-learning baseline for :class:`environment.GridWorld`."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TypeAlias

from environment import GridWorld, State
from modules.episodic_memory import EpisodicMemory
from modules.working_memory import WorkingMemory
from modules.world_model import WorldModel
from modules.intrinsic_motivation import IntrinsicMotivation

QTable: TypeAlias = list[list[list[list[float]]]]


class FeatureQLearningAgent:
	"""Linear Q-learning agent using layout-relative and safety features."""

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
		self.action_count = env.action_count
		self.learning_rate = learning_rate
		self.discount_factor = discount_factor
		self.rng = random.Random(seed)
		self.feature_count = 12
		self.weights = [
			[0.0 for _ in range(self.feature_count)]
			for _ in range(self.action_count)
		]

	def features(self, env: GridWorld, state: State) -> list[float]:
		row, column, has_resource = state
		target = env.GOAL if has_resource else env.RESOURCE
		target_row_delta = (target[0] - row) / max(1, env.ROWS - 1)
		target_column_delta = (target[1] - column) / max(1, env.COLUMNS - 1)
		target_distance = (
			abs(target[0] - row) + abs(target[1] - column)
		) / (env.ROWS + env.COLUMNS - 2)
		observation = env.observation()

		safety: list[float] = []
		offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
		for row_delta, column_delta in offsets:
			candidate = (row + row_delta, column + column_delta)
			safe = (
				0 <= candidate[0] < env.ROWS
				and 0 <= candidate[1] < env.COLUMNS
				and candidate not in env.OBSTACLES
			)
			safety.append(float(safe))

		obstacle_count = sum(
			1 for grid_row in observation for code in grid_row if code == 1
		) / (env.ROWS * env.COLUMNS)
		return [
			1.0,
			row / max(1, env.ROWS - 1),
			column / max(1, env.COLUMNS - 1),
			float(has_resource),
			target_row_delta,
			target_column_delta,
			1.0 - target_distance,
			obstacle_count,
			*safety,
		]

	def values(self, env: GridWorld, state: State) -> list[float]:
		features = self.features(env, state)
		return [
			sum(weight * feature for weight, feature in zip(action_weights, features))
			for action_weights in self.weights
		]

	def select_action(self, env: GridWorld, state: State, epsilon: float = 0.0) -> int:
		if not 0.0 <= epsilon <= 1.0:
			raise ValueError("epsilon must be in [0, 1]")
		if self.rng.random() < epsilon:
			valid_actions = [
				action
				for action, safe in enumerate(self.features(env, state)[8:12])
				if safe > 0.0
			]
			if valid_actions:
				return self.rng.choice(valid_actions)
			return self.rng.randrange(self.action_count)

		action_values = self.values(env, state)
		valid_actions = [
			action
			for action, safe in enumerate(self.features(env, state)[8:12])
			if safe > 0.0
		]
		candidates = valid_actions or list(range(self.action_count))
		best_value = max(action_values[action] for action in candidates)
		best_actions = [
			action for action in candidates if action_values[action] == best_value
		]
		return self.rng.choice(best_actions)

	def update(
		self,
		env: GridWorld,
		state: State,
		action: int,
		reward: float,
		next_env: GridWorld,
		next_state: State,
		terminated: bool,
	) -> float:
		features = self.features(env, state)
		current_value = sum(
			weight * feature
			for weight, feature in zip(self.weights[action], features)
		)
		future_value = 0.0 if terminated else max(self.values(next_env, next_state))
		target = reward + self.discount_factor * future_value
		error = target - current_value
		for index, feature in enumerate(features):
			self.weights[action][index] += self.learning_rate * error * feature
		return error

	def record_transition(
		self,
		state: State,
		action: int,
		next_state: State,
		reward: float,
		terminated: bool,
		prediction_error: float = 0.0,
	) -> None:
		del state, action, next_state, reward, terminated, prediction_error

	def save(self, path: str | Path) -> None:
		destination = Path(path)
		destination.parent.mkdir(parents=True, exist_ok=True)
		with destination.open("w", encoding="utf-8") as file:
			json.dump({"type": "feature", "weights": self.weights}, file)

	def load(self, path: str | Path) -> None:
		with Path(path).open(encoding="utf-8") as file:
			checkpoint = json.load(file)
		if checkpoint.get("type") != "feature":
			raise ValueError("checkpoint is not a feature-agent checkpoint")
		weights = checkpoint["weights"]
		if len(weights) != self.action_count or any(len(row) != self.feature_count for row in weights):
			raise ValueError("feature weights do not match the configured agent")
		self.weights = weights


class QLearningAgent:
	"""A small, reproducible tabular Q-learning agent."""

	def __init__(
		self,
		env: GridWorld,
		*,
		learning_rate: float = 0.1,
		discount_factor: float = 0.95,
		seed: int = 0,
		working_memory: WorkingMemory | None = None,
		episodic_memory: EpisodicMemory | None = None,
		world_model: WorldModel | None = None,
		intrinsic_motivation: IntrinsicMotivation | None = None,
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
		self.working_memory = working_memory
		self.episodic_memory = episodic_memory
		self.world_model = world_model
		self.intrinsic_motivation = intrinsic_motivation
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

	def record_transition(
		self,
		state: State,
		action: int,
		next_state: State,
		reward: float,
		terminated: bool,
		prediction_error: float = 0.0,
	) -> None:
		"""Record one transition without changing the policy's decisions."""
		if self.working_memory is not None:
			self.working_memory.add(
				state,
				action=action,
				reward=reward,
				prediction_error=prediction_error,
			)
		if self.episodic_memory is not None:
			self.episodic_memory.add(
				state,
				action,
				next_state,
				reward,
				terminated,
				prediction_error,
			)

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
