"""High-level goal selection and obstacle-aware path planning."""

from __future__ import annotations

from collections import deque

State = tuple[int, int, int]
Position = tuple[int, int]


class GoalPlanner:
    """Select a resource or goal subgoal and find a shortest path to it."""

    def __init__(
        self,
        resource: Position,
        goal: Position,
        obstacles: frozenset[Position],
        rows: int,
        columns: int,
    ) -> None:
        self.resource = resource
        self.goal = goal
        self.obstacles = obstacles
        self.rows = rows
        self.columns = columns

    def select_goal(self, state: State) -> Position:
        row, column, has_resource = state
        del row, column
        return self.goal if has_resource else self.resource

    def shortest_path(self, state: State) -> list[Position]:
        start = (state[0], state[1])
        target = self.select_goal(state)
        return self._shortest_path(start, target)

    def select_action(self, state: State) -> int:
        path = self.shortest_path(state)
        if len(path) < 2:
            return 0
        start = (state[0], state[1])
        next_position = path[1]
        row_delta = next_position[0] - start[0]
        column_delta = next_position[1] - start[1]
        if row_delta < 0:
            return 0
        if row_delta > 0:
            return 1
        if column_delta < 0:
            return 2
        if column_delta > 0:
            return 3
        return 0

    def _shortest_path(self, start: Position, target: Position) -> list[Position]:
        if start == target:
            return [start]

        queue: deque[Position] = deque([start])
        previous: dict[Position, Position | None] = {start: None}
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))

        while queue:
            position = queue.popleft()
            for row_delta, column_delta in offsets:
                neighbor = (
                    position[0] + row_delta,
                    position[1] + column_delta,
                )
                if neighbor in previous:
                    continue
                if not (
                    0 <= neighbor[0] < self.rows
                    and 0 <= neighbor[1] < self.columns
                ):
                    continue
                if neighbor in self.obstacles:
                    continue
                previous[neighbor] = position
                if neighbor == target:
                    path: list[Position] = [target]
                    cursor = position
                    while cursor is not None:
                        path.append(cursor)
                        cursor = previous[cursor]
                    path.reverse()
                    return path
                queue.append(neighbor)

        return [start]
