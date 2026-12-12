"""One reproducible trajectory, with optional read-only boundary diagnostics."""

from __future__ import annotations

from dataclasses import asdict, replace
from random import Random

from .models import SearchState
from .policies.base import Policy
from .tree_source import TreeSource
from nir_stage2.resources import resource_groups


def boundary_pressure(policy: Policy, state: SearchState) -> dict[str, float]:
    if not getattr(policy, "supports_pressure", True):
        return None
    probabilities = policy.probabilities(state, state.nodes)
    return {
        "depth": sum(
            probabilities[node.node_id]
            for node in state.nodes
            if node.depth == state.max_depth
        ),
        "width": sum(
            probabilities[node.node_id]
            for node in state.nodes
            if node.depth < state.max_depth
            and node.revealed_children == state.child_limit(node)
        ),
    }


def simulate(
    source: TreeSource,
    policy: Policy,
    *,
    budget: int,
    rng: Random,
    diagnostics: bool = True,
) -> dict:
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    root = source.observation(source.root_id, 0)
    nodes = {root.node_id: root}
    best = root
    events = []
    planning_usage, generation_usage = [], []
    charged_parents = set()

    def record(step, parent_id, revealed, pressure):
        return {
            "step": step,
            "parent_id": parent_id,
            "revealed_node": asdict(revealed),
            "best_node_id": best.node_id,
            "best_mae": best.mae,
            "best_depth": best.depth,
            "visits": {nid: node.visits for nid, node in nodes.items()},
            "revealed_children": {
                nid: node.revealed_children for nid, node in nodes.items()
            },
            "boundary_pressure": pressure,
            "resources": resource_groups(planning_usage, generation_usage),
        }

    events.append(record(0, None, root, None))
    for step in range(1, budget + 1):
        state = SearchState(
            tuple(nodes.values()),
            source.branch_factor,
            source.max_depth,
            root_branch_factor=source.root_branch_factor,
            budget=budget,
        )
        if not state.eligible:
            break
        pressure = boundary_pressure(policy, state) if diagnostics else None
        parent_id = policy.select_parent(state, rng)
        if parent_id not in {node.node_id for node in state.eligible}:
            raise ValueError("policy selected an ineligible parent")
        parent = nodes[parent_id]
        child = source.reveal(parent_id, parent.revealed_children, len(nodes))
        if child.node_id in nodes:
            raise ValueError("source revealed an already known child")
        if parent_id not in charged_parents:
            planning_usage.extend(source.planning_usage.get(parent_id, ()))
            charged_parents.add(parent_id)
        generation_usage.extend(source.generation_usage.get(child.node_id, ()))
        nodes[parent_id] = replace(
            parent, revealed_children=parent.revealed_children + 1
        )
        nodes[child.node_id] = child
        current = child.node_id
        while current is not None:
            node = nodes[current]
            nodes[current] = replace(node, visits=node.visits + 1)
            current = node.parent_id
        if child.mae is not None and child.mae < best.mae:
            best = child
        events.append(record(step, parent_id, nodes[child.node_id], pressure))
    return {
        "events": events,
        "requested_budget": budget,
        "actual_budget": len(events) - 1,
        "stop_reason": (
            "budget_reached" if len(events) - 1 == budget else "tree_exhausted"
        ),
    }
