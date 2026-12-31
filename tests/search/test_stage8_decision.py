"""Compare the step-five intervention with exhaustive simulation."""

from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from random import Random
import sys

import pytest

from nir_search.tree_source import StoredNode, TreeSource
from nir_search.simulator import simulate
from nir_search.policies.base import greedy_node
from nir_stage2.resources import RequestUsage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/search/final"))
from decision import paths


def toy(order, flips):
    # Grandchildren of each level-two parent are identical, so their order is immaterial.
    nodes = {}

    def add(key, parent, depth, mae, children):
        nodes[key] = StoredNode(
            key,
            parent,
            depth,
            "PASS" if mae is not None else "ERROR",
            mae,
            -mae if mae is not None else None,
            tuple(children),
        )

    add("r", None, 0, 10, order)
    for i, k in enumerate("abc"):
        pair = [k + "x", k + "y"]
        add(k, "r", 1, [11, 11, 14][i], pair[::-1] if flips[i] else pair)
        for j, c in enumerate(pair):
            add(c, k, 2, [[None, 8], [9, 13], [6, 14]][i][j], [c + "0", c + "1"])
            for suffix in "01":
                add(c + suffix, c, 3, 1 + 2 * i + j, [])
    planning = {key: (RequestUsage(),) * 2 for key in nodes}
    generation = {key: (RequestUsage(),) for key in nodes if key != "r"}
    return TreeSource("toy", "r", 2, 3, nodes, "hash", {}, planning, generation, 3)


class Intervention:
    def __init__(self, name):
        self.name = name

    def select_parent(self, state, rng):
        if len(state.nodes) < 4:
            return "r"
        if len(state.nodes) == 5:
            roots = sorted(state.nodes[1:4], key=lambda n: n.mae)
            forced = {
                "deeper": state.nodes[4],
                "same_parent": roots[0],
                "second_branch": roots[1],
                "third": roots[2],
            }
            if self.name in forced:
                return forced[self.name].node_id
        return greedy_node(state.eligible).node_id


def test_decisions_against_all_orders():
    expected = defaultdict(float)
    actual = defaultdict(float)
    for order in permutations("abc"):
        for flips in product([False, True], repeat=3):
            tree = toy(order, flips)
            for name in ("greedy", "deeper", "same_parent", "second_branch", "third"):
                events = simulate(
                    tree,
                    Intervention(name),
                    budget=10,
                    rng=Random(0),
                    diagnostics=False,
                )["events"]
                for step in (5, 10):
                    event = events[step]
                    key = (
                        step,
                        100 * (1 - event["best_mae"] / 10),
                        event["resources"]["total"]["requests"],
                    )
                    if name != "third":
                        expected[name, key] += 1 / 48
                    if name in ("third", "second_branch"):
                        expected["other_random", key] += 1 / 96
    for row in paths(tree, True):
        actual[row["action"], (row["budget"], row["gain"], row["requests"])] += row[
            "probability"
        ]
    assert dict(actual) == pytest.approx(dict(expected))
