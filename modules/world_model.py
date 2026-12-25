"""Tabular world model for predicting deterministic grid-world transitions."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, TypedDict

State = tuple[int, int, int]


class WorldModelOutcome(TypedDict):
    state: State
    reward: float
    terminated: bool
    visit_count: int


class WorldModel:
    """Learn transition outcomes with counts and averaged rewards."""

    def __init__(self) -> None:
        self._outcome_counts: dict[
            tuple[State, int], dict[tuple[State, bool], int]
        ] = defaultdict(dict)
        self._reward_totals: dict[tuple[State, int], dict[tuple[State, bool], float]] = defaultdict(dict)

    def observe(
        self,
        state: State,
        action: int,
        next_state: State,
        reward: float,
        terminated: bool,
    ) -> float:
        """Record an outcome and return prediction error before updating."""
        error = self.prediction_error(
            state,
            action,
            next_state,
            reward,
            terminated,
        )
        key = (state, action)
        outcome = (next_state, terminated)
        counts = self._outcome_counts[key]
        counts[outcome] = counts.get(outcome, 0) + 1
        rewards = self._reward_totals[key]
        rewards[outcome] = rewards.get(outcome, 0.0) + reward

        return error

    def predict(
        self,
        state: State,
        action: int,
    ) -> tuple[State | None, float, bool | None]:
        """Predict the most frequent observed outcome for a state-action pair."""
        key = (state, action)
        counts = self._outcome_counts.get(key)
        if not counts:
            return None, 0.0, None

        outcome = max(counts, key=lambda item: counts[item])
        next_state, terminated = outcome
        reward = self._reward_totals[key][outcome] / counts[outcome]
        return next_state, reward, terminated

    def prediction_error(
        self,
        state: State,
        action: int,
        actual_next_state: State,
        actual_reward: float,
        actual_terminated: bool,
    ) -> float:
        predicted_state, predicted_reward, predicted_terminated = self.predict(state, action)
        state_error = 0.0 if predicted_state == actual_next_state else 1.0
        reward_error = abs(predicted_reward - actual_reward)
        terminal_error = (
            0.0
            if predicted_terminated is None
            else float(predicted_terminated != actual_terminated)
        )
        return state_error + reward_error + terminal_error

    def outcome_for(self, state: State, action: int) -> WorldModelOutcome | None:
        key = (state, action)
        counts = self._outcome_counts.get(key)
        if not counts:
            return None
        outcome = max(counts, key=lambda item: counts[item])
        next_state, terminated = outcome
        return {
            "state": next_state,
            "reward": self._reward_totals[key][outcome] / counts[outcome],
            "terminated": terminated,
            "visit_count": counts[outcome],
        }

    def visited_state_actions(self) -> Iterable[tuple[State, int]]:
        return iter(self._outcome_counts)

    def clear(self) -> None:
        self._outcome_counts.clear()
        self._reward_totals.clear()

    def __len__(self) -> int:
        return len(self._outcome_counts)
