"""Bounded episodic experience storage and retrieval."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterator

State = tuple[int, int, int]


@dataclass(frozen=True)
class Experience:
    state: State
    action: int
    next_state: State
    reward: float
    terminated: bool
    prediction_error: float = 0.0


class EpisodicMemory:
    """Store experiences and retrieve or replay useful examples."""

    def __init__(self, capacity: int = 5000, *, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._experiences: deque[Experience] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def add(
        self,
        state: State,
        action: int,
        next_state: State,
        reward: float,
        terminated: bool,
        prediction_error: float = 0.0,
    ) -> Experience:
        experience = Experience(
            state=state,
            action=action,
            next_state=next_state,
            reward=reward,
            terminated=terminated,
            prediction_error=prediction_error,
        )
        self._experiences.append(experience)
        return experience

    def retrieve_similar(self, state: State, limit: int = 5) -> list[Experience]:
        """Retrieve experiences with the smallest grid-state distance."""
        if limit < 1:
            return []

        def distance(experience: Experience) -> tuple[int, int]:
            row_delta = experience.state[0] - state[0]
            column_delta = experience.state[1] - state[1]
            resource_delta = experience.state[2] != state[2]
            return (abs(row_delta) + abs(column_delta) + int(resource_delta), abs(row_delta) + abs(column_delta))

        ranked = sorted(self._experiences, key=distance)
        return ranked[:limit]

    def retrieve_successful(self, limit: int = 5) -> list[Experience]:
        successful = [experience for experience in self._experiences if experience.reward >= 10.0]
        successful.sort(key=lambda experience: experience.reward, reverse=True)
        return successful[:limit]

    def sample(self, batch_size: int) -> list[Experience]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not self._experiences:
            return []
        population = list(self._experiences)
        return [self._rng.choice(population) for _ in range(min(batch_size, len(population)))]

    def replay_batch(self, batch_size: int = 32) -> list[Experience]:
        """Mix high-prediction-error and successful experiences with random replay."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not self._experiences:
            return []

        prioritized = sorted(
            self._experiences,
            key=lambda experience: abs(experience.prediction_error) + max(0.0, experience.reward),
            reverse=True,
        )
        selected: list[Experience] = prioritized[: batch_size // 2]
        remaining = batch_size - len(selected)
        selected.extend(self.sample(remaining))

        unique: list[Experience] = []
        seen: set[int] = set()
        for experience in selected:
            marker = id(experience)
            if marker not in seen:
                seen.add(marker)
                unique.append(experience)
        return unique

    def clear(self) -> None:
        self._experiences.clear()

    def __len__(self) -> int:
        return len(self._experiences)

    def __iter__(self) -> Iterator[Experience]:
        return iter(self._experiences)
