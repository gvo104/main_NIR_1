"""Flat PUCT matching the pinned ERA implementation, with eligibility masking."""

import math

from .base import Policy, quality


class FUTSPolicy(Policy):
    def __init__(self, c_puct: float = 1.0):
        if isinstance(c_puct, bool) or not math.isfinite(c_puct) or c_puct < 0:
            raise ValueError("c_puct must be finite and nonnegative")
        self.c_puct = c_puct

    def acquisition_scores(self, state):
        nodes = state.nodes
        count = len(nodes)
        ranked = sorted(nodes, key=quality)
        ranks = {
            node.node_id: rank / (count - 1) if count > 1 else 0.5
            for rank, node in enumerate(ranked)
        }
        total_visits = sum(node.visits for node in nodes)
        return {
            node.node_id: ranks[node.node_id]
            + self.c_puct / count * math.sqrt(total_visits) / (1 + node.visits)
            for node in nodes
        }

    def probabilities(self, state, candidates):
        scores = self.acquisition_scores(state)
        winner = max(candidates, key=lambda node: scores[node.node_id]).node_id
        return {node.node_id: float(node.node_id == winner) for node in candidates}
