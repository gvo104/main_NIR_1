from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path
from random import Random
import sys

import pytest

from nir_search.models import ObservedNode, SearchState
from nir_search.policies import make_policy
from nir_search.policies.epsilon_greedy import EpsilonGreedyPolicy
from nir_search.policies.futs import FUTSPolicy
from nir_search.simulator import simulate

ROOT = Path(__file__).resolve().parents[2]


def example_state():
    return SearchState(
        (
            ObservedNode("root", None, 0, "PASS", 10.0, -10.0, 0, 3, 1),
            ObservedNode("equal", "root", 1, "PASS", 10.0, -10.0, 1, 2, 0),
            ObservedNode("failed", "root", 1, "EXECUTION_ERROR", None, None, 2, 1, 0),
        ),
        2,
        3,
    )


def test_policy_distributions_and_ties():
    state = example_state()
    assert make_policy("random").probabilities(state, state.nodes) == dict.fromkeys(
        ("root", "equal", "failed"), 1 / 3
    )
    greedy = make_policy("greedy")
    assert greedy.select_parent(state, Random(0)) == "root"
    assert make_policy("epsilon_greedy", epsilon=0).probabilities(
        state, state.nodes
    ) == greedy.probabilities(state, state.nodes)
    assert make_policy("epsilon_greedy", epsilon=1).probabilities(
        state, state.nodes
    ) == make_policy("random").probabilities(state, state.nodes)
    assert EpsilonGreedyPolicy(0.3).probabilities(state, state.nodes)[
        "failed"
    ] == pytest.approx(0.1)
    assert greedy.probabilities(state, (state.nodes[2],)) == {"failed": 1.0}


@pytest.mark.parametrize("value", [-1, 2, float("nan"), float("inf"), True])
def test_invalid_epsilon(value):
    with pytest.raises(ValueError):
        EpsilonGreedyPolicy(value)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_c_puct(value):
    with pytest.raises(ValueError):
        FUTSPolicy(value)


def test_futs_matches_pinned_upstream_including_tied_and_failed_scores(
    small_tree, monkeypatch
):
    # Import the reference without writing bytecode into the pinned submodule.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location(
        "search_reference_futs", ROOT / "third_party/era/implementation/futs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for state in (example_state(), SearchState(example_state().nodes[:1], 2, 3)):
        nodes = [
            module.Node(
                index=i,
                parent_index=None if i == 0 else 0,
                solution=module.Solution(""),
                score=n.score if n.score is not None else -math.inf,
                num_visits=n.visits,
            )
            for i, n in enumerate(state.nodes)
        ]
        module.compute_rank_scores(nodes)
        module.compute_pucts(nodes, c_puct=1.0)
        policy = FUTSPolicy(1.0)
        assert list(policy.acquisition_scores(state).values()) == pytest.approx(
            [n.puct for n in nodes]
        )
        expected = max(nodes, key=lambda n: n.puct).index
        assert policy.select_parent(state, Random(0)) == state.nodes[expected].node_id
    assert FUTSPolicy().acquisition_scores(
        SearchState((ObservedNode("r", None, 0, "PASS", 1, -1, 0),), 2, 2)
    ) == {"r": 0.5}
    result = simulate(small_tree, make_policy("greedy"), budget=6, rng=Random(0))
    reference = [module.Node(0, None, module.Solution(""), -10)]
    indexes = {"n000": 0}
    for event in result["events"][1:]:
        observed = event["revealed_node"]
        indexes[observed["node_id"]] = len(reference)
        node = module.Node(
            len(reference),
            indexes[event["parent_id"]],
            module.Solution(""),
            observed["score"] if observed["score"] is not None else -math.inf,
        )
        reference.append(node)
        module.backpropagate_visit(reference, node)
        assert event["visits"] == {
            nid: reference[index].num_visits for nid, index in indexes.items()
        }


def test_observations_are_immutable_and_contain_no_hidden_payload():
    state = example_state()
    fields = {field.name for field in dataclasses.fields(state.nodes[0])}
    assert not fields.intersection({"children", "code", "oracle", "tree", "validation"})
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.nodes[0].mae = 0
    with pytest.raises(ValueError, match="unknown policy"):
        make_policy("unknown")
