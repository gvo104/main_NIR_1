"""Common policy interface and deterministic tie handling."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from random import Random
from typing import Mapping

from ..models import ObservedNode, SearchState


def quality(node: ObservedNode) -> float:
    return node.score if node.score is not None else -math.inf


def greedy_node(candidates: tuple[ObservedNode, ...]) -> ObservedNode:
    # max retains the first item: callers preserve discovery order.
    return max(candidates, key=quality)


def uniform(candidates: tuple[ObservedNode, ...]) -> dict[str, float]:
    return {node.node_id: 1 / len(candidates) for node in candidates}


class Policy(ABC):
    @abstractmethod
    def probabilities(
        self, state: SearchState, candidates: tuple[ObservedNode, ...]
    ) -> Mapping[str, float]:
        """Return probabilities using observations only; never consume RNG."""

    def select_parent(self, state: SearchState, rng: Random) -> str:
        candidates = state.eligible
        if not candidates:
            raise ValueError("no eligible parent")
        probabilities = self.probabilities(state, candidates)
        expected = {node.node_id for node in candidates}
        if (
            set(probabilities) != expected
            or any(not math.isfinite(p) or p < 0 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-12)
        ):
            raise ValueError("invalid policy probability distribution")
        positive = [
            (node.node_id, probabilities[node.node_id])
            for node in candidates
            if probabilities[node.node_id] > 0
        ]
        if len(positive) == 1:
            return positive[0][0]
        draw = rng.random()
        cumulative = 0.0
        for node_id, probability in positive:
            cumulative += probability
            if draw < cumulative:
                return node_id
        return positive[-1][0]
