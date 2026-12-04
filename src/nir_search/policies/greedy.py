"""Select the best observed parent, with discovery-order ties."""

from .base import Policy, greedy_node


class GreedyPolicy(Policy):
    def probabilities(self, state, candidates):
        winner = greedy_node(candidates).node_id
        return {node.node_id: float(node.node_id == winner) for node in candidates}
