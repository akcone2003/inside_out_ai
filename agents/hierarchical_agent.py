"""Two-level controller for resource-then-goal behavior."""

from __future__ import annotations

from pathlib import Path

from environment import GridWorld, State
from modules.planning import GoalPlanner
from modules.adaptive_communication import AdaptiveCommunication


class HierarchicalAgent:
    """A high-level goal controller paired with a shortest-path low-level controller."""

    def __init__(
        self,
        env: GridWorld,
        *,
        hierarchy_enabled: bool = True,
        communication_enabled: bool = True,
        adaptive_communication: bool = True,
    ) -> None:
        self.env = env
        self.hierarchy_enabled = hierarchy_enabled
        self.communication_enabled = communication_enabled
        self.communication = AdaptiveCommunication(
            initial_weight=0.5,
            learning_rate=0.05,
            gate_threshold=0.5,
            adaptive=adaptive_communication,
        )
        self.planner = GoalPlanner(
            resource=env.RESOURCE,
            goal=env.GOAL,
            obstacles=env.OBSTACLES,
            rows=env.ROWS,
            columns=env.COLUMNS,
        )

    def select_goal(self, state: State) -> tuple[int, int]:
        if not self.hierarchy_enabled:
            return (-1, -1)
        return self.planner.select_goal(state)

    def select_action(self, state: State, epsilon: float = 0.0) -> int:
        del epsilon
        if not self.hierarchy_enabled:
            # Ablation: no high-level target, so use low-level upward/rightward bias.
            row, column, _ = state
            if row < GridWorld.ROWS - 1:
                candidate = (row + 1, column)
                if candidate not in self.env.OBSTACLES:
                    return GridWorld.DOWN
            if column < GridWorld.COLUMNS - 1:
                return GridWorld.RIGHT
            return GridWorld.UP
        if self.communication_enabled:
            planner_message = 1.0 if state[2] == 0 else 1.0
            if not self.communication.gate(
                "planner", "low_level", planner_message
            ):
                return self._fallback_action(state)
        return self.planner.select_action(state)

    def _fallback_action(self, state: State) -> int:
        row, column, _ = state
        if column < GridWorld.COLUMNS - 1:
            return GridWorld.RIGHT
        if row < GridWorld.ROWS - 1:
            return GridWorld.DOWN
        return GridWorld.UP

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State,
        terminated: bool,
    ) -> float:
        del state, action, next_state
        if self.communication_enabled:
            return self.communication.update(
                "planner",
                "low_level",
                reward,
                message_strength=1.0,
            )
        del terminated
        return 0.0

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "hierarchy_enabled=" + str(self.hierarchy_enabled) + "\n",
            encoding="utf-8",
        )
