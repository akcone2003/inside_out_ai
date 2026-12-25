"""Deterministic grid-world used by the tabular baseline agent."""

from __future__ import annotations

from typing import TypedDict, TypeAlias

State: TypeAlias = tuple[int, int, int]


class Layout(TypedDict):
	start: tuple[int, int]
	resource: tuple[int, int]
	goal: tuple[int, int]
	obstacles: frozenset[tuple[int, int]]


LAYOUTS: dict[str, Layout] = {
	"original": {
		"start": (0, 0),
		"resource": (3, 3),
		"goal": (7, 7),
		"obstacles": frozenset({(1, 3), (2, 2), (2, 3), (4, 4), (5, 2)}),
	},
	"held_out_a": {
		"start": (0, 7),
		"resource": (4, 1),
		"goal": (7, 0),
		"obstacles": frozenset({(1, 5), (2, 5), (3, 2), (3, 3), (5, 4), (6, 1)}),
	},
	"held_out_b": {
		"start": (7, 7),
		"resource": (1, 4),
		"goal": (0, 0),
		"obstacles": frozenset({(1, 1), (2, 3), (3, 5), (4, 2), (5, 6), (6, 4)}),
	},
}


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

	def __init__(
		self,
		max_steps: int = 128,
		*,
		start: tuple[int, int] | None = None,
		resource: tuple[int, int] | None = None,
		goal: tuple[int, int] | None = None,
		obstacles: frozenset[tuple[int, int]] | None = None,
	) -> None:
		if max_steps < 1:
			raise ValueError("max_steps must be at least 1")
		self.START = start or self.START
		self.RESOURCE = resource or self.RESOURCE
		self.GOAL = goal or self.GOAL
		self.OBSTACLES = obstacles if obstacles is not None else self.OBSTACLES

		positions = (self.START, self.RESOURCE, self.GOAL)
		if any(not (0 <= row < self.ROWS and 0 <= column < self.COLUMNS) for row, column in positions):
			raise ValueError("layout positions must be inside the 8x8 grid")
		if len(set(positions)) != len(positions):
			raise ValueError("start, resource, and goal must occupy distinct positions")
		if any(not (0 <= row < self.ROWS and 0 <= column < self.COLUMNS) for row, column in self.OBSTACLES):
			raise ValueError("obstacles must be inside the 8x8 grid")
		if set(positions) & self.OBSTACLES:
			raise ValueError("obstacles cannot overlap start, resource, or goal")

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

	def observation(self) -> tuple[tuple[int, ...], ...]:
		"""Return a 8x8 layout-aware observation with stable entity codes."""
		grid: list[tuple[int, ...]] = []
		for row in range(self.ROWS):
			cells: list[int] = []
			for column in range(self.COLUMNS):
				position = (row, column)
				if position in self.OBSTACLES:
					code = 1
				elif position == self.agent_position:
					code = 2
				elif position == self.RESOURCE and not self.has_resource:
					code = 3
				elif position == self.GOAL:
					code = 4
				else:
					code = 0
				cells.append(code)
			grid.append(tuple(cells))
		return tuple(grid)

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
