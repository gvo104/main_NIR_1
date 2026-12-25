from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import MappingProxyType

import pytest

from nir_search.child_order import reorder_children
from nir_search.config import ComparisonConfig
from nir_search.order_sensitivity import (
    aggregate_orders,
    paired_results,
    run_sensitivity,
)
from nir_search.policies import make_policy
from nir_search.simulator import simulate


def test_stored_order_is_identical_and_reverse_changes_only_order(small_tree):
    stored = reorder_children(small_tree, mode="stored")
    assert stored == small_tree
    original = simulate(small_tree, make_policy("random"), budget=6, rng=Random(1))
    assert simulate(stored, make_policy("random"), budget=6, rng=Random(1)) == original
    reverse = reorder_children(small_tree, mode="reverse")
    for nid, before in small_tree.nodes.items():
        after = reverse.nodes[nid]
        assert after.children == tuple(reversed(before.children))
        assert replace(after, children=before.children) == before
    assert reverse.oracle_mae == small_tree.oracle_mae
    assert small_tree.nodes["n000"].children == ("n001", "n002")


def test_permutations_independent_of_quality_iteration_order_and_policy(small_tree):
    shuffled = reorder_children(small_tree, mode="shuffled", seed=42)
    changed = replace(
        small_tree,
        nodes=MappingProxyType(
            {
                nid: replace(node, mae=123, score=-123)
                for nid, node in reversed(list(small_tree.nodes.items()))
            }
        ),
    )
    other = reorder_children(changed, mode="shuffled", seed=42)
    assert {nid: n.children for nid, n in shuffled.nodes.items()} == {
        nid: n.children for nid, n in other.nodes.items()
    }
    assert shuffled == reorder_children(small_tree, mode="shuffled", seed=42)
    assert (
        len(
            {
                tuple(
                    n.children
                    for n in reorder_children(
                        small_tree, mode="shuffled", seed=s
                    ).nodes.values()
                )
                for s in range(20)
            }
        )
        > 1
    )
    for node in shuffled.nodes.values():
        assert set(node.children) == set(small_tree.nodes[node.node_id].children)


@pytest.mark.parametrize(
    "mode,seed",
    [
        ("unknown", None),
        ("shuffled", None),
        ("shuffled", True),
        ("shuffled", -1),
        ("stored", 1),
    ],
)
def test_invalid_order_parameters(small_tree, mode, seed):
    with pytest.raises(ValueError):
        reorder_children(small_tree, mode=mode, seed=seed)


def test_sensitivity_runner_reproduces_results_and_records_shared_permutations(
    tmp_path, monkeypatch, small_tree
):
    from nir_search import order_sensitivity

    monkeypatch.setattr(order_sensitivity, "load_tree", lambda path: small_tree)
    config = ComparisonConfig(
        (Path("fixture"),),
        ("random", "greedy", "epsilon_greedy", "futs"),
        (2, 6),
        (0, 1),
    )
    first = run_sensitivity(
        config,
        experiment_id="first",
        random_orders=3,
        policy_seeds=2,
        artifact_root=tmp_path,
        progress=lambda s: None,
    )
    second = run_sensitivity(
        config,
        experiment_id="second",
        random_orders=3,
        policy_seeds=2,
        artifact_root=tmp_path,
        progress=lambda s: None,
    )
    expected_count = (3 + 2) * (2 * 2 + 2)
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETE"
    assert manifest["trajectory_count"] == expected_count
    for name, checksum in manifest["outputs"].items():
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == checksum
        assert (first / name).read_bytes() == (second / name).read_bytes()
    with gzip.open(first / "trajectories.jsonl.gz", "rt") as file:
        trajectories = list(map(json.loads, file))
    assert len(trajectories) == expected_count
    orders = {
        o["order_id"]: o["children"]
        for o in json.loads((first / "orders.json").read_text())["orders"]
    }
    seeds = {}
    for run in trajectories:
        assert run["actual_budget"] == 6
        key = (run["policy"], run["seed"])
        assert seeds.setdefault(key, run["derived_seed"]) == run["derived_seed"]
        counters = {}
        for event in run["events"][1:]:
            parent = event["parent_id"]
            index = counters.get(parent, 0)
            assert (
                orders[run["order_id"]][parent][index]
                == event["revealed_node"]["node_id"]
            )
            counters[parent] = index + 1
    with (first / "runs.csv").open() as file:
        assert len(list(csv.DictReader(file))) == expected_count * 2
    with pytest.raises(FileExistsError):
        run_sensitivity(
            config,
            experiment_id="first",
            random_orders=3,
            policy_seeds=2,
            artifact_root=tmp_path,
        )


def test_resume_preserves_complete_orders_and_recalculates_truncated_tail(
    tmp_path, monkeypatch, small_tree
):
    from nir_search import order_sensitivity

    monkeypatch.setattr(order_sensitivity, "load_tree", lambda path: small_tree)
    config = ComparisonConfig(
        (Path("fixture"),), ("random", "greedy", "bg_mcts"), (2, 6), (0, 1)
    )
    kwargs = dict(
        random_orders=3, policy_seeds=2, artifact_root=tmp_path, progress=lambda s: None
    )
    original = run_sensitivity(config, experiment_id="original", **kwargs)
    manifest_path = original / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "RUNNING"
    manifest_path.write_text(json.dumps(manifest))
    archive = original / "trajectories.jsonl.gz"
    archive.write_bytes(archive.read_bytes()[:-80])
    result = run_sensitivity(
        config, experiment_id="resumed", resume_from=original, **kwargs
    )
    recovered = json.loads((result / "manifest.json").read_text())
    assert 0 < recovered["restored_orders"] < 5
    assert recovered["outputs"] == manifest["outputs"]


def test_order_aggregation_and_paired_counts():
    rows = []
    for order, futs, greedy in ((0, 5, 6), (1, 7, 7), (2, 9, 8)):
        for name, mae in (("futs", futs), ("greedy", greedy)):
            rows.append(
                {
                    "scope": "overall",
                    "order_id": str(order),
                    "mode": "shuffled",
                    "policy": name,
                    "budget": 10,
                    "best_mae_mean": mae,
                    **{
                        k: 0.0
                        for k in (
                            "oracle_gap_mean",
                            "beats_baseline_mean",
                            "found_optimum_mean",
                            "error_attempts_mean",
                            "depth_pressure_mean",
                            "width_pressure_mean",
                        )
                    },
                }
            )
    aggregate = next(r for r in aggregate_orders(rows) if r["policy"] == "futs")
    assert aggregate["mae_mean"] == 7
    assert aggregate["mae_min"] == 5 and aggregate["mae_max"] == 9
    assert aggregate["mae_median"] == 7
    pairs = paired_results(rows)
    assert pairs[0]["left_policy"] == "futs"
    assert pairs[0]["left_better"] == pairs[0]["equal"] == pairs[0]["right_better"] == 1
    assert pairs[0]["mean_mae_difference_left_minus_right"] == 0
