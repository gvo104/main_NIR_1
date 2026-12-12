"""Finite-tree adaptations of ExTS, AB-MCTS-A and budget-guided MCTS."""

import math
from statistics import mean, pvariance

from .base import Policy


def reward(node, baseline):
    if node.mae is None:
        return 0.0
    if baseline == 0:
        return 1.0 if node.mae == 0 else 0.0
    return 1.0 / (1.0 + node.mae / baseline)


def quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo = math.floor(position)
    hi = math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


class AdaptivePolicy(Policy):
    # These methods draw random variables during hierarchical selection. An
    # exact distribution over all parents is not available for the diagnostic.
    supports_pressure = False

    def __init__(self, mode, params=None):
        self.mode = mode
        self.params = params or {}

    def probabilities(self, state, candidates):
        raise NotImplementedError("hierarchical selection has no analytic distribution")

    def select_parent(self, state, rng):
        nodes = state.nodes
        children = {node.node_id: [] for node in nodes}
        for node in nodes[1:]:
            children[node.parent_id].append(node)
        eligible = {node.node_id for node in state.eligible}
        reachable = set(eligible)
        for node in reversed(nodes):
            if node.node_id in reachable and node.parent_id is not None:
                reachable.add(node.parent_id)
        baseline = nodes[0].mae
        scores = {node.node_id: reward(node, baseline) for node in nodes}
        descendants = {}
        for node in reversed(nodes):
            descendants[node.node_id] = [node]
            for child in children[node.node_id]:
                descendants[node.node_id].extend(descendants[child.node_id])
        successful = [scores[n.node_id] for n in nodes if n.mae is not None]
        low, high = min(successful), max(successful)

        def shaped(value):
            if high == low:
                return 0.5
            normalized = (value - low) / (high - low)
            return math.expm1(
                normalized / self.params.get("temperature", 0.3)
            ) / math.expm1(1 / self.params.get("temperature", 0.3))

        def ext_value(node, parent_visits):
            group = descendants[node.node_id]
            valid = [shaped(scores[n.node_id]) for n in group if n.mae is not None]
            success = len(valid) / len(group)
            exploitation = (
                success ** self.params.get("alpha", math.sqrt(2)) * mean(valid)
                if valid
                else 0.0
            )
            return exploitation + math.sqrt(parent_visits) / (1 + len(group))

        def beta(values):
            prior = self.params.get("prior", 1.0)
            return rng.betavariate(
                prior + sum(values), prior + len(values) - sum(values)
            )

        node = nodes[0]
        while True:
            available = [
                child for child in children[node.node_id] if child.node_id in reachable
            ]
            can_expand = node.node_id in eligible
            if not available:
                if can_expand:
                    return node.node_id
                raise RuntimeError("no reachable parent")

            if self.mode == "exts":
                score = scores[node.node_id]
                if node.depth and score < quantile(
                    successful, self.params.get("tau", 0.25)
                ):
                    can_expand = False
                # M0=3 is at least the maximum width of these frozen trees.
                if can_expand:
                    group = descendants[node.node_id]
                    valid = [scores[n.node_id] for n in group if n.mae is not None]
                    success = len(valid) / len(group)
                    fair_visits = max(
                        1,
                        mean(
                            len(descendants[c.node_id]) for c in children[node.node_id]
                        ),
                    )
                    count = max(1, math.floor(fair_visits * success))
                    sample = (
                        [shaped(rng.choice(valid)) for _ in range(count)]
                        if valid
                        else [0.0]
                    )
                    virtual = success ** self.params.get("alpha", math.sqrt(2)) * mean(
                        sample
                    ) + math.sqrt(len(group)) / (1 + fair_visits)
                else:
                    virtual = -math.inf
                best = max(
                    available,
                    key=lambda child: ext_value(child, len(descendants[node.node_id])),
                )
                if virtual > ext_value(best, len(descendants[node.node_id])):
                    return node.node_id
                node = best

            elif self.mode == "ab_mcts":
                direct = [scores[c.node_id] for c in children[node.node_id]]
                continuing = [
                    scores[n.node_id]
                    for c in children[node.node_id]
                    for n in descendants[c.node_id][1:]
                ]
                if can_expand and beta(direct) > beta(continuing):
                    return node.node_id
                node = max(
                    available,
                    key=lambda child: beta(
                        [scores[n.node_id] for n in descendants[child.node_id]]
                    ),
                )

            else:
                rho = 1 - (len(nodes) - 1) / state.budget
                all_children = children[node.node_id]
                child_scores = [scores[c.node_id] for c in all_children]
                virtual = (
                    mean(child_scores)
                    + self.params.get("widening", 1.0) * rho * pvariance(child_scores)
                    if can_expand
                    else -math.inf
                )
                denominator = sum(math.exp(scores[c.node_id]) for c in all_children)

                def bg_value(child):
                    group = descendants[child.node_id]
                    avg = mean(scores[n.node_id] for n in group)
                    prior = math.exp(scores[child.node_id]) / denominator
                    return avg + rho * self.params.get(
                        "c", math.sqrt(2)
                    ) * prior * math.sqrt(
                        math.log(max(1, len(descendants[node.node_id]))) / len(group)
                    )

                best = max(available, key=bg_value)
                if virtual > bg_value(best):
                    return node.node_id
                node = best
