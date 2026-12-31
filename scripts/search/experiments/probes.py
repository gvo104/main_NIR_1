"""Measure probe counts and depth at the exact stopping prefixes."""

from collections import defaultdict
from dataclasses import replace
from math import fsum
from random import Random

from nir_search.models import SearchState
from nir_search.policies import make_policy
from nir_search.policies.base import greedy_node, quality
from stage8_search import CAPS, EPS

VARIANTS = (
    "greedy",
    "dfs",
    "probe_greedy",
    "probe_dfs",
    "first1",
    "best1",
    "first2",
    "best2",
    "first3",
    "best3",
)


class LimitedProbes:
    def __init__(self, limit, best):
        self.limit = limit
        self.best = best
        self.greedy = make_policy("greedy")
        self.dfs = make_policy("dfs")

    def select_parent(self, state, rng):
        root = state.nodes[0]
        children = [n for n in state.nodes if n.parent_id == root.node_id]
        if any(quality(n) > quality(root) for n in children):
            return self.greedy.select_parent(state, rng)
        if len(children) < self.limit:
            return root.node_id
        if len(state.nodes) == len(children) + 1:
            eligible = tuple(n for n in state.eligible if n.parent_id == root.node_id)
            return (greedy_node(eligible) if self.best else eligible[0]).node_id
        return self.dfs.select_parent(state, rng)


def probe_policy(name):
    if name.startswith(("first", "best")):
        return LimitedProbes(int(name[-1]), name.startswith("best"))
    return make_policy(name)


def prefixes(tree, policy, steps=(5, 10), caps=()):
    """Traverse each prefix once, preserving the exposed state and the actual cost."""
    root = tree.observation(tree.root_id, 0)
    rng = Random(0)
    horizon = max((*steps, *caps))
    outcomes = defaultdict(lambda: defaultdict(float))

    def visit(nodes, best, weight, cost, depth, probes):
        step = len(nodes) - 1
        key = (best.node_id, step, cost, depth, probes)
        if step in steps:
            outcomes["reveals", step][key] += weight
        if step == horizon:
            return
        state = SearchState(
            nodes, tree.branch_factor, tree.max_depth, tree.root_branch_factor, horizon
        )
        parent = policy.select_parent(state, rng)
        seen = {n.node_id: n for n in nodes}
        candidates = [c for c in tree.nodes[parent].children if c not in seen]
        price = 1 + int(not seen[parent].revealed_children) * len(
            tree.planning_usage.get(parent, ())
        )
        for cap in caps:
            if cost <= cap < cost + price:
                outcomes["requests", cap][key] += weight
        if step >= max(steps, default=0) and cost + price > max(caps, default=0):
            return
        cursor = parent
        while cursor is not None:
            current = seen[cursor]
            seen[cursor] = replace(
                current,
                visits=current.visits + 1,
                revealed_children=current.revealed_children + (cursor == parent),
            )
            cursor = current.parent_id
        prefix = tuple(seen.values())
        for child in candidates:
            node = replace(tree.observation(child, step + 1), visits=1)
            winner = node if node.mae is not None and node.mae < best.mae else best
            # A probe is a root expansion before the first descent.
            visit(
                (*prefix, node),
                winner,
                weight / len(candidates),
                cost + price,
                max(depth, node.depth),
                probes + int(depth <= 1 and parent == root.node_id),
            )

    visit((root,), root, 1.0, 0, 0, 0)
    if len(outcomes) != len(steps) + len(caps):
        raise ValueError("Missing horizon")
    for (unit, budget), paths in outcomes.items():
        if abs(fsum(paths.values()) - 1) > EPS:
            raise ValueError("Invalid probability mass")
        for (node, step, cost, depth, probes), prob in paths.items():
            yield dict(
                unit=unit,
                budget=budget,
                node=node,
                reveals=step,
                requests=cost,
                depth=depth,
                probes=probes,
                probability=prob,
            )


def probe_rows(tree):
    root = tree.nodes[tree.root_id]
    hit = any(
        tree.nodes[c].mae is not None and tree.nodes[c].mae < root.mae
        for c in root.children
    )
    for name in VARIANTS:
        groups = defaultdict(list)
        for row in prefixes(tree, probe_policy(name), caps=CAPS):
            groups[row["unit"], row["budget"]].append(row)
        for (unit, budget), rows in groups.items():

            def average(field):
                return fsum(r["probability"] * r[field] for r in rows)

            gain = 100 * (
                1
                - fsum(r["probability"] * tree.nodes[r["node"]].mae for r in rows)
                / root.mae
            )
            winner = fsum(r["probability"] * tree.nodes[r["node"]].depth for r in rows)
            yield dict(
                policy=name,
                unit=unit,
                budget=budget,
                hit=hit,
                gain=gain,
                reveals=average("reveals"),
                probes=average("probes"),
                depth=average("depth"),
                winner_depth=winner,
                requests=average("requests"),
                planning=average("requests") - average("reveals"),
                generation=average("reveals"),
            )
