"""Deterministic root probes and depth-first continuations for stage 7."""

from .base import Policy, greedy_node, quality


class RootSwitch(Policy):
    """Infer the phase from observations, so sharing a policy across runs is safe."""

    def __init__(
        self, *, full_start=False, fixed=None, temporary=False, best_branch=False
    ):
        if fixed not in (None, "dfs", "greedy"):
            raise ValueError("unknown continuation")
        self.full_start = full_start
        self.fixed = fixed
        self.temporary = temporary
        self.best_branch = best_branch

    def choose(self, state, candidates):
        root = state.nodes[0]
        children = [n for n in state.nodes if n.parent_id == root.node_id]
        hit = any(quality(n) > quality(root) for n in children)
        if self.fixed is None:
            if (hit and not self.full_start) or (
                self.temporary and any(quality(n) > quality(root) for n in state.nodes)
            ):
                return greedy_node(candidates)
        if (
            self.full_start or self.fixed is None
        ) and root.revealed_children < state.child_limit(root):
            return root
        if self.fixed == "greedy" or (self.fixed is None and hit):
            return greedy_node(candidates)
        # Only the first descent after the probes uses the best root child.
        if self.best_branch and len(state.nodes) == len(children) + 1:
            return greedy_node(candidates)
        return max(candidates, key=lambda n: n.depth)

    def probabilities(self, state, candidates):
        winner = self.choose(state, candidates)
        return {n.node_id: float(n.node_id == winner.node_id) for n in candidates}


# Separate from the seven-policy protocol frozen for stages 3–6.
SWITCH_OPTIONS = {
    "dfs": dict(fixed="dfs"),
    "probe_greedy": dict(full_start=True, fixed="greedy"),
    "probe_dfs": dict(full_start=True, fixed="dfs"),
    "full_switch": dict(full_start=True),
    "early": {},
    "temporary": dict(temporary=True),
    "best_branch": dict(best_branch=True),
    "best_temporary": dict(best_branch=True, temporary=True),
}
