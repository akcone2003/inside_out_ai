"""Intrinsic rewards for novelty and world-model learning progress."""

from __future__ import annotations

from collections import defaultdict

State = tuple[int, int, int]


class IntrinsicMotivation:
    """Combine visit novelty with prediction learning progress."""

    def __init__(
        self,
        *,
        novelty_weight: float = 1.0,
        surprise_weight: float = 0.25,
        progress_weight: float = 0.5,
    ) -> None:
        if novelty_weight < 0.0 or surprise_weight < 0.0 or progress_weight < 0.0:
            raise ValueError("intrinsic weights must be non-negative")
        self.novelty_weight = novelty_weight
        self.surprise_weight = surprise_weight
        self.progress_weight = progress_weight
        self._visits: dict[tuple[State, int], int] = defaultdict(int)
        self._previous_errors: dict[tuple[State, int], float] = {}

    def compute(
        self,
        state: State,
        action: int,
        prediction_error: float,
    ) -> float:
        key = (state, action)
        self._visits[key] += 1
        visits = self._visits[key]

        novelty = 1.0 / (visits ** 0.5)
        surprise = max(0.0, prediction_error)
        previous_error = self._previous_errors.get(key)
        learning_progress = (
            0.0
            if previous_error is None
            else max(0.0, previous_error - surprise)
        )
        self._previous_errors[key] = surprise

        return (
            self.novelty_weight * novelty
            + self.surprise_weight * surprise
            + self.progress_weight * learning_progress
        )

    def visit_count(self, state: State, action: int) -> int:
        return self._visits[(state, action)]

    def clear(self) -> None:
        self._visits.clear()
        self._previous_errors.clear()

    def __len__(self) -> int:
        return len(self._visits)
