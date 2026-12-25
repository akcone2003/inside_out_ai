"""Short-term memory for recent agent observations and actions."""

from __future__ import annotations

from collections import deque
from typing import Iterable, TypeAlias

State: TypeAlias = tuple[int, int, int]


class WorkingMemory:
    """Keep a bounded window of recent states, actions, rewards, and prediction errors."""

    def __init__(self, capacity: int = 8) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.states: deque[State] = deque(maxlen=capacity)
        self.actions: deque[int] = deque(maxlen=capacity)
        self.rewards: deque[float] = deque(maxlen=capacity)
        self.prediction_errors: deque[float] = deque(maxlen=capacity)

    def add(
        self,
        state: State,
        action: int | None = None,
        reward: float | None = None,
        prediction_error: float | None = None,
    ) -> None:
        """Append one working-memory event."""
        self.states.append(state)
        self.actions.append(-1 if action is None else action)
        self.rewards.append(0.0 if reward is None else reward)
        self.prediction_errors.append(
            0.0 if prediction_error is None else prediction_error
        )

    def snapshot(self) -> dict[str, list[object]]:
        """Return a copy suitable for observation or serialization."""
        return {
            "states": list(self.states),
            "actions": list(self.actions),
            "rewards": list(self.rewards),
            "prediction_errors": list(self.prediction_errors),
        }

    def recent_states(self, limit: int | None = None) -> list[State]:
        states = list(self.states)
        if limit is None:
            return states
        if limit < 1:
            return []
        return states[-limit:]

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.prediction_errors.clear()

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self) -> Iterable[State]:
        return iter(self.states)
