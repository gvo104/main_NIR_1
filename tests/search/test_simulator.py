from __future__ import annotations

from dataclasses import replace
from random import Random

import pytest

from nir_search.metrics import budget_metrics, summarize
from nir_search.models import ObservedNode, SearchState
from nir_search.policies import make_policy
from nir_search.simulator import boundary_pressure, simulate


def test_stored_order_errors_budget_and_debug_expansion(small_tree):
    result = simulate(small_tree, make_policy("greedy"), budget=20, rng=Random(0))
    assert [event["revealed_node"]["node_id"] for event in result["events"]] == [
        "n000",
        "n001",
        "n002",
        "n005",
        "n006",
        "n003",
        "n004",
    ]
    assert result["actual_budget"] == 6
    assert result["stop_reason"] == "tree_exhausted"
    assert result["events"][1]["best_mae"] == 10.0
    assert result["events"][5]["parent_id"] == "n001"
    assert result["events"][5]["best_mae"] == 1.0
    assert result["events"][0]["visits"] == {"n000": 0}
    assert result["events"][-1]["visits"] == {
        "n000": 6,
        "n001": 3,
        "n002": 3,
        "n005": 1,
        "n006": 1,
        "n003": 1,
        "n004": 1,
    }
    metrics = budget_metrics(result, 20, baseline_mae=10, oracle_mae=1)
    assert metrics["error_attempts"] == 2
    assert metrics["actual_budget"] == 6
    assert metrics["oracle_gap"] == 0
    assert metrics["first_improvement_step"] == 5
    assert metrics["found_optimum"]


@pytest.mark.parametrize("name", ["random", "greedy", "epsilon_greedy", "futs"])
def test_budget_prefixes_and_diagnostics_do_not_consume_rng(small_tree, name):
    full = simulate(small_tree, make_policy(name), budget=6, rng=Random(42))
    short = simulate(small_tree, make_policy(name), budget=3, rng=Random(42))
    assert full["events"][:4] == short["events"]
    plain = simulate(
        small_tree, make_policy(name), budget=6, rng=Random(42), diagnostics=False
    )
    assert [{**e, "boundary_pressure": None} for e in full["events"]] == plain["events"]


def test_depth_and_width_pressure_are_distinct():
    state = SearchState(
        (
            ObservedNode("root", None, 0, "PASS", 10, -10, 0, 2, 2),
            ObservedNode("branch", "root", 1, "PASS", 20, -20, 1, 1, 0),
            ObservedNode("leaf", "branch", 2, "PASS", 5, -5, 2, 1, 0),
        ),
        2,
        2,
    )
    assert boundary_pressure(make_policy("greedy"), state) == {"depth": 1, "width": 0}
    root_best = replace(
        state, nodes=(replace(state.nodes[0], score=0, mae=0), *state.nodes[1:])
    )
    assert boundary_pressure(make_policy("greedy"), root_best) == {
        "depth": 0,
        "width": 1,
    }
    assert boundary_pressure(make_policy("random"), state) == pytest.approx(
        {"depth": 1 / 3, "width": 1 / 3}
    )
    assert make_policy("greedy").select_parent(state, Random()) == "branch"


def test_illegal_policy_stops_run(small_tree):
    class Illegal:
        def select_parent(self, state, rng):
            return "hidden-node"

    with pytest.raises(ValueError, match="ineligible"):
        simulate(small_tree, Illegal(), budget=2, rng=Random(), diagnostics=False)


def test_zero_budget(small_tree):
    result = simulate(small_tree, make_policy("random"), budget=0, rng=Random())
    assert len(result["events"]) == 1
    assert budget_metrics(result, 0, baseline_mae=10, oracle_mae=1)["oracle_gap"] == 9


def test_aggregation_weights_trees_equally(small_tree):
    trajectory = simulate(small_tree, make_policy("greedy"), budget=1, rng=Random())
    base = budget_metrics(trajectory, 1, baseline_mae=10, oracle_mae=1)
    rows = [{"tree_id": "a", "policy": "random", **base} for _ in range(10)]
    rows.append({"tree_id": "b", "policy": "random", **base, "best_mae": 20})
    combined = next(row for row in summarize(rows) if row["scope"] == "overall")
    assert combined["best_mae_mean"] == 15
    assert combined["tree_count"] == 2


def test_hidden_metrics_do_not_influence_selection(small_tree):
    # Change an unseen child's result: the first selected parent must be unchanged.
    changed = dict(small_tree.nodes)
    changed["n003"] = replace(changed["n003"], mae=0, score=0)
    other = replace(small_tree, nodes=changed)
    for name in ("random", "greedy", "epsilon_greedy", "futs"):
        left = simulate(small_tree, make_policy(name), budget=2, rng=Random(11))
        right = simulate(other, make_policy(name), budget=2, rng=Random(11))
        assert left == right
