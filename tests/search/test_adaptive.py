from dataclasses import replace
from random import Random

import pytest

from nir_search.models import ObservedNode, SearchState
from nir_search.policies import make_policy
from nir_search.policies.adaptive import quantile, reward
from nir_search.simulator import simulate


def test_rewards_and_quantile():
    node = ObservedNode("a", None, 0, "PASS", 10, -10, 0)
    assert reward(node, 10) == 0.5
    assert reward(replace(node, mae=0), 0) == 1
    assert reward(node, 0) == 0
    assert reward(replace(node, mae=None), 10) == 0
    assert quantile([0, 1, 2], 0.25) == 0.5


@pytest.mark.parametrize("name", ["exts", "ab_mcts", "bg_mcts"])
def test_adaptive_is_reproducible_legal_and_diagnostics_are_side_effect_free(
    small_tree, name
):
    def run(diagnostics):
        return simulate(
            small_tree,
            make_policy(name),
            budget=6,
            rng=Random(42),
            diagnostics=diagnostics,
        )

    first, second = run(True), run(True)
    assert first == second
    assert first["actual_budget"] == 6
    assert all(event["boundary_pressure"] is None for event in first["events"])
    assert first == run(False)
    assert len({event["revealed_node"]["node_id"] for event in first["events"]}) == 7


@pytest.mark.parametrize("name", ["exts", "ab_mcts", "bg_mcts"])
def test_adaptive_selection_cannot_see_unrevealed_nodes(small_tree, name):
    changed = dict(small_tree.nodes)
    changed["n003"] = replace(changed["n003"], mae=0, score=0)
    other = replace(small_tree, nodes=changed)
    left = simulate(small_tree, make_policy(name), budget=2, rng=Random(11))
    right = simulate(other, make_policy(name), budget=2, rng=Random(11))
    assert [event["parent_id"] for event in left["events"]] == [
        event["parent_id"] for event in right["events"]
    ]


def test_bg_uses_specified_budget():
    nodes = (
        ObservedNode("r", None, 0, "PASS", 10, -10, 0, 2, 1),
        ObservedNode("a", "r", 1, "PASS", 0.1, -0.1, 1, 1, 1),
        ObservedNode("b", "a", 2, "PASS", 1, -1, 2, 0, 0),
    )
    policy = make_policy("bg_mcts")
    short = SearchState(nodes, 3, 4, budget=2)
    long = SearchState(nodes, 3, 4, budget=100)
    assert policy.select_parent(short, Random(0)) == "r"
    assert policy.select_parent(long, Random(0)) == "b"


def test_budget_aware_comparison_runs_each_budget_separately(tmp_path):
    import csv
    import json
    from dataclasses import replace

    from nir_search.comparison import run_comparison
    from nir_search.config import load_config

    config = replace(
        load_config("config/search.toml"),
        policies=("bg_mcts", "exts", "ab_mcts"),
        seeds=(0, 1),
        budgets=(2, 4),
    )
    first = run_comparison(config, experiment_id="first", artifact_root=tmp_path)
    second = run_comparison(config, experiment_id="second", artifact_root=tmp_path)
    assert (first / "trajectories.jsonl").read_bytes() == (
        second / "trajectories.jsonl"
    ).read_bytes()
    rows = list(csv.DictReader((first / "runs.csv").open()))
    assert len(rows) == 10
    trajectories = [
        json.loads(line)
        for line in (first / "trajectories.jsonl").read_text().splitlines()
    ]
    bg = [row for row in trajectories if row["policy"] == "bg_mcts"]
    assert [row["planned_budget"] for row in bg] == [2, 4]
    assert all(row["requested_budget"] == row["planned_budget"] for row in bg)
    assert all(row["depth_pressure_mean"] == "" for row in rows)


def test_adaptive_sensitivity_supports_paired_budgets(tmp_path):
    import csv
    from dataclasses import replace

    from nir_search.config import load_config
    from nir_search.order_sensitivity import run_sensitivity

    config = replace(
        load_config("config/search.toml"),
        policies=("greedy", "exts", "ab_mcts", "bg_mcts"),
        seeds=(0, 1),
        budgets=(2, 4),
    )
    result = run_sensitivity(
        config,
        experiment_id="test",
        random_orders=2,
        policy_seeds=2,
        artifact_root=tmp_path,
        progress=lambda _: None,
    )
    rows = list(csv.DictReader((result / "runs.csv").open()))
    assert {row["budget"] for row in rows} == {"2", "4"}
    assert len(rows) == 4 * (1 + 2 + 2 + 1) * 2


def test_adaptive_parameters_are_loaded_and_validated(tmp_path):
    from nir_search.config import ROOT, load_config

    original = (ROOT / "config/search.toml").read_text()
    path = tmp_path / "settings.toml"
    path.write_text(
        original
        + "\n[exts]\ntemperature = 0.5\ntau = 0.4\n[ab_mcts]\nprior = 2.0\n[bg_mcts]\nc = 0.3\nwidening = 0.7\n"
    )
    config = load_config(path)
    assert config.adaptive["exts"]["temperature"] == 0.5
    assert make_policy("bg_mcts", adaptive=config.adaptive).params["widening"] == 0.7
    path.write_text(original + "\n[exts]\ntau = 2\n")
    with pytest.raises(ValueError, match="tau"):
        load_config(path)


def test_exts_fair_share_includes_exhausted_children():
    class RecordingRandom(Random):
        def __init__(self):
            super().__init__(0)
            self.samples = 0

        def choice(self, values):
            self.samples += 1
            return super().choice(values)

    nodes = (
        ObservedNode("root", None, 0, "PASS", 10, -10, 0, 4, 2),
        ObservedNode("exhausted", "root", 1, "PASS", 20, -20, 1, 4, 3),
        ObservedNode("available", "root", 1, "PASS", 10, -10, 2, 0, 0),
        ObservedNode("leaf", "exhausted", 2, "PASS", 10, -10, 3, 1, 0),
        ObservedNode("leaf2", "exhausted", 2, "PASS", 10, -10, 4, 1, 0),
        ObservedNode("leaf3", "exhausted", 2, "PASS", 10, -10, 5, 1, 0),
    )
    state = SearchState(nodes, 3, 2, root_branch_factor=3, budget=10)
    # The exhausted subtree has four observed nodes and the available one has
    # one. Their fair share is 2.5, resulting in two virtual samples.
    rng = RecordingRandom()
    make_policy("exts").select_parent(state, rng)
    assert rng.samples == 2


def test_ab_mcts_updates_gen_and_continue_from_observed_rewards():
    class RecordingBeta:
        def __init__(self):
            self.parameters = []

        def betavariate(self, alpha, beta):
            self.parameters.append((alpha, beta))
            return 1.0 if len(self.parameters) == 1 else 0.0

    nodes = (
        ObservedNode("root", None, 0, "PASS", 10, -10, 0, 3, 2),
        ObservedNode("a", "root", 1, "PASS", 5, -5, 1, 2, 1),
        ObservedNode("b", "root", 1, "PASS", 20, -20, 2, 1, 0),
        ObservedNode("c", "a", 2, "PASS", 2, -2, 3, 1, 0),
    )
    state = SearchState(nodes, 3, 3, root_branch_factor=3, budget=10)
    rng = RecordingBeta()
    assert make_policy("ab_mcts").select_parent(state, rng) == "root"
    assert len(rng.parameters) == 2
    assert rng.parameters[0] == pytest.approx((2, 2))
    assert rng.parameters[1] == pytest.approx((11 / 6, 7 / 6))
