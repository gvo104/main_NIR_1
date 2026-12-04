"""Mixture of uniform exploration and greedy exploitation."""

import math

from .base import Policy, greedy_node


class EpsilonGreedyPolicy(Policy):
    def __init__(self, epsilon: float = 0.1):
        if (
            isinstance(epsilon, bool)
            or not math.isfinite(epsilon)
            or not 0 <= epsilon <= 1
        ):
            raise ValueError("epsilon must be finite and between 0 and 1")
        self.epsilon = epsilon

    def probabilities(self, state, candidates):
        winner = greedy_node(candidates).node_id
        return {
            node.node_id: self.epsilon / len(candidates)
            + (1 - self.epsilon) * (node.node_id == winner)
            for node in candidates
        }
