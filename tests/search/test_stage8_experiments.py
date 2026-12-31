"""Regression tests for the counterfactual controls and limited root probes."""

from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
import sys

import pytest

from nir_search.policies import make_policy
from nir_search.simulator import simulate
from nir_stage2.resources import RequestUsage

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "scripts/search/experiments")
)
from stage8_experiments import inventory
from structure import restrict, shuffle_scores, root_hit
from probes import prefixes, probe_policy


@pytest.mark.parametrize("kind", ["level", "packet"])
def test_shuffle_invariants(small_tree, kind):
    nodes = dict(small_tree.nodes)
    nodes["n003"] = replace(nodes["n003"], mae=9.0, score=-9.0)
    nodes["n005"] = replace(nodes["n005"], mae=2.0, score=-2.0)
    tree = replace(small_tree, nodes=nodes)
    for seed in range(10):
        control = shuffle_scores(tree, kind, seed)
        assert control == shuffle_scores(tree, kind, seed)
        assert root_hit(control) == root_hit(tree)
        assert all(control.nodes[k] == v for k, v in nodes.items() if v.depth <= 1)
        assert all(
            (n.mae is None) == (control.nodes[k].mae is None) for k, n in nodes.items()
        )
        assert Counter(n.mae for n in nodes.values()) == Counter(
            n.mae for n in control.nodes.values()
        )
        if kind == "packet":
            assert control.nodes == nodes  # The two error masks differ.


def test_pruning_removes_unreachable_nodes_and_limits(small_tree):
    pruned = restrict(small_tree, depth=2, roots=("n001",), seed=7)
    assert pruned.root_branch_factor == pruned.branch_factor == 1
    assert len(pruned.nodes) == 3
    assert "n002" not in pruned.nodes and "n005" not in pruned.nodes
    assert {n for node in pruned.nodes.values() for n in node.children} == set(
        pruned.nodes
    ) - {"n000"}
    assert pruned.oracle_mae == min(
        n.mae for n in pruned.nodes.values() if n.mae is not None
    )
    assert len(small_tree.nodes) == 7
    shallow = restrict(small_tree, depth=1)
    assert len(shallow.nodes) == 3 and shallow.oracle_mae == 10


@pytest.mark.parametrize(
    "name", ["first1", "best1", "first2", "best2", "probe_greedy", "probe_dfs"]
)
def test_exact_probes_match_full_order_enumeration(small_tree, name):
    tree = replace(
        small_tree,
        planning_usage={"n000": (RequestUsage(),) * 2, "n001": (RequestUsage(),) * 3},
        generation_usage={
            n: (RequestUsage(),) for n in small_tree.nodes if n != "n000"
        },
    )
    actual = Counter()
    for r in prefixes(
        tree, probe_policy(name), steps=(1, 2, 3), caps=(2, 3, 4, 5, 6, 7)
    ):
        actual[
            r["unit"],
            r["budget"],
            r["node"],
            r["reveals"],
            r["requests"],
            r["depth"],
            r["probes"],
        ] += r["probability"]
    expected = Counter()
    for flags in product([False, True], repeat=3):
        nodes = dict(tree.nodes)
        for nid, flip in zip(("n000", "n001", "n002"), flags, strict=True):
            if flip:
                nodes[nid] = replace(nodes[nid], children=nodes[nid].children[::-1])
        events = simulate(
            replace(tree, nodes=nodes),
            probe_policy(name),
            budget=6,
            rng=Random(0),
            diagnostics=False,
        )["events"]
        for unit, budgets in [("reveals", (1, 2, 3)), ("requests", (2, 3, 4, 5, 6, 7))]:
            for budget in budgets:
                prefix = [
                    e
                    for e in events
                    if (
                        e["step"]
                        if unit == "reveals"
                        else e["resources"]["total"]["requests"]
                    )
                    <= budget
                ]
                last = prefix[-1]
                depth = max(e["revealed_node"]["depth"] for e in prefix)
                probes = 0
                for event in prefix[1:]:
                    if event["parent_id"] != "n000":
                        break
                    probes += 1
                expected[
                    unit,
                    budget,
                    last["best_node_id"],
                    last["step"],
                    last["resources"]["total"]["requests"],
                    depth,
                    probes,
                ] += (
                    1 / 8
                )
    assert dict(actual) == pytest.approx(dict(expected))


def test_root_still_available_after_probe_limit(small_tree):
    nodes = dict(small_tree.nodes)
    nodes["n001"] = replace(nodes["n001"], status="PASS", mae=11.0, score=-11.0)
    tree = replace(small_tree, nodes=nodes)
    events = simulate(
        tree, probe_policy("best1"), budget=3, rng=Random(0), diagnostics=False
    )["events"]
    assert [e["parent_id"] for e in events[1:]] == ["n000", "n001", "n001"]
    nodes["n001"] = replace(nodes["n001"], mae=9.0, score=-9.0)
    hit = replace(tree, nodes=nodes)
    assert list(prefixes(hit, probe_policy("first1"), steps=(3,))) == list(
        prefixes(hit, probe_policy("best1"), steps=(3,))
    )


def test_separate_inventory(tmp_path):
    (tmp_path / "report.csv").write_text("a")
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "other").mkdir()
    assert set(inventory(tmp_path)) == {"report.csv"}


def test_packet_moves_both_scores_together(small_tree):
    nodes = {
        key: replace(node, mae=number, score=-number, status="PASS")
        for number, (key, node) in enumerate(small_tree.nodes.items(), 1)
    }
    tree = replace(small_tree, nodes=nodes)

    def packets(source):
        return sorted(
            tuple(source.nodes[c].mae for c in source.nodes[p].children)
            for p in ("n001", "n002")
        )

    variants = [shuffle_scores(tree, "packet", seed) for seed in range(20)]
    assert all(packets(v) == packets(tree) for v in variants)
    assert any(v.nodes["n003"] != tree.nodes["n003"] for v in variants)


def test_ties_and_errors_are_charged(small_tree):
    nodes = dict(small_tree.nodes)
    nodes["n002"] = replace(nodes["n002"], mae=10.0, score=-10.0)
    tree = replace(small_tree, nodes=nodes)
    dist = list(prefixes(tree, probe_policy("best2"), steps=(2, 3)))
    assert all(
        r["node"] == "n000" and r["requests"] == 2 for r in dist if r["budget"] == 2
    )
    assert all(r["depth"] == 2 and r["requests"] == 3 for r in dist if r["budget"] == 3)
    assert all(r["probes"] == 2 for r in dist)


def test_width_one_has_no_twentieth_reveal():
    from nir_search.stage7 import development_trees
    from structure import shape_rows
    from unittest.mock import patch

    tree = next(development_trees())[1]
    with patch(
        "structure.variants", return_value=[("width1", 0, restrict(tree, seed=0))]
    ):
        rows = list(shape_rows(tree))
    assert len(rows) == 12
    assert all(r["available"] == (r["budget"] < 20) for r in rows)
    assert all("gain" not in r for r in rows if r["budget"] == 20)
