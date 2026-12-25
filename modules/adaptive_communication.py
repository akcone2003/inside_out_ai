"""Adaptive communication weights between hierarchical modules."""

from __future__ import annotations


class AdaptiveCommunication:
    """Gate and adapt a directed connection between modules."""

    def __init__(
        self,
        *,
        initial_weight: float = 0.5,
        learning_rate: float = 0.05,
        gate_threshold: float = 0.5,
        adaptive: bool = True,
    ) -> None:
        if not 0.0 <= initial_weight <= 1.0:
            raise ValueError("initial_weight must be in [0, 1]")
        if learning_rate < 0.0:
            raise ValueError("learning_rate must be non-negative")
        if not 0.0 <= gate_threshold <= 1.0:
            raise ValueError("gate_threshold must be in [0, 1]")

        self.learning_rate = learning_rate
        self.gate_threshold = gate_threshold
        self.adaptive = adaptive
        self.weights: dict[tuple[str, str], float] = {
            ("planner", "low_level"): initial_weight,
        }

    def weight(self, source: str, target: str) -> float:
        return self.weights.get((source, target), 0.0)

    def gate(self, source: str, target: str, message_strength: float = 1.0) -> bool:
        if not 0.0 <= message_strength <= 1.0:
            raise ValueError("message_strength must be in [0, 1]")
        gated_weight = self.weight(source, target) * message_strength
        return gated_weight >= self.gate_threshold

    def update(
        self,
        source: str,
        target: str,
        outcome_reward: float,
        message_strength: float = 1.0,
    ) -> float:
        """Update a directed connection using signed environmental feedback."""
        if not self.adaptive:
            return self.weight(source, target)

        key = (source, target)
        old_weight = self.weights.get(key, 0.5)
        feedback = 1.0 if outcome_reward >= 10.0 else -1.0
        adjustment = self.learning_rate * feedback * message_strength
        new_weight = min(1.0, max(0.0, old_weight + adjustment))
        self.weights[key] = new_weight
        return new_weight

    def snapshot(self) -> dict[tuple[str, str], float]:
        return dict(self.weights)

    def set_weight(self, source: str, target: str, weight: float) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.weights[(source, target)] = weight
