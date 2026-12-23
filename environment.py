"""Deterministic grid-world used by the tabular baseline agent."""

from __future__ import annotations

from typing import TypeAlias

State: TypeAlias = tuple[int, int, int]


class GridWorld:
	"""An 8x8 grid where the agent must collect a resource before the goal.

	``step`` follows the Gymnasium-style five-value convention:
	``(state, reward, terminated, truncated, info)``. Reaching the goal with
	the resource terminates successfully; the step limit truncates an episode.
	Reaching the goal without the resource is not terminal.
	"""

	UP, DOWN, LEFT, RIGHT = range(4)
	ACTIONS = (UP, DOWN, LEFT, RIGHT)
	ACTION_NAMES = ("up", "down", "left", "right")

	ROWS = 8
	COLUMNS = 8
	START = (0, 0)
	RESOURCE = (3, 3)
	GOAL = (7, 7)
	OBSTACLES = frozenset(
		{
			(1, 3),
			(2, 2),
			(2, 3),
			(4, 4),
			(5, 2),
		}
	)

	STEP_REWARD = -0.01
	RESOURCE_REWARD = 1.0
	GOAL_REWARD = 10.0

	def __init__(self, max_steps: int = 128) -> None:
		if max_steps < 1:
			raise ValueError("max_steps must be at least 1")
		self.max_steps = max_steps
		self.agent_position = self.START
		self.has_resource = False
		self.steps = 0
		self._terminated = False
		self._truncated = False

	@property
	def state_shape(self) -> tuple[int, int, int]:
		"""Return the dimensions needed for a tabular state representation."""
		return (self.ROWS, self.COLUMNS, 2)

	@property
	def action_count(self) -> int:
		return len(self.ACTIONS)

	def _state(self) -> State:
		row, column = self.agent_position
		return (row, column, int(self.has_resource))

	def reset(self, *, seed: int | None = None) -> State:
		"""Restore the deterministic start state. ``seed`` is accepted for API compatibility."""
		del seed  # The baseline environment has no stochastic transitions.
		self.agent_position = self.START
		self.has_resource = False
		self.steps = 0
		self._terminated = False
		self._truncated = False
		return self._state()

	def step(
		self, action: int
	) -> tuple[State, float, bool, bool, dict[str, int | bool]]:
		"""Apply an action and return state, reward, termination flags, and info."""
		if self._terminated or self._truncated:
			raise RuntimeError("Episode has ended; call reset() before step().")
		if isinstance(action, bool) or action not in self.ACTIONS:
			raise ValueError(f"action must be an integer from 0 to 3; got {action!r}")

		row, column = self.agent_position
		offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
		row_offset, column_offset = offsets[action]
		candidate = (row + row_offset, column + column_offset)

		if (
			0 <= candidate[0] < self.ROWS
			and 0 <= candidate[1] < self.COLUMNS
			and candidate not in self.OBSTACLES
		):
			self.agent_position = candidate

		reward = self.STEP_REWARD
		collected_resource = False
		if self.agent_position == self.RESOURCE and not self.has_resource:
			self.has_resource = True
			collected_resource = True
			reward += self.RESOURCE_REWARD

		self.steps += 1
		success = self.agent_position == self.GOAL and self.has_resource
		if success:
			reward += self.GOAL_REWARD
			self._terminated = True
		elif self.steps >= self.max_steps:
			self._truncated = True

		info: dict[str, int | bool] = {
			"collected_resource": collected_resource,
			"has_resource": self.has_resource,
			"success": success,
			"steps": self.steps,
		}
		return self._state(), reward, self._terminated, self._truncated, info

	def render(self) -> str:
		"""Return a readable ASCII representation of the current grid."""
		rows: list[str] = []
		for row in range(self.ROWS):
			cells: list[str] = []
			for column in range(self.COLUMNS):
				position = (row, column)
				if position == self.agent_position:
					cell = "A"
				elif position in self.OBSTACLES:
					cell = "#"
				elif position == self.RESOURCE and not self.has_resource:
					cell = "R"
				elif position == self.GOAL:
					cell = "G"
				else:
					cell = "."
				cells.append(cell)
			rows.append(" ".join(cells))
		return "\n".join(rows)
