from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from nir_search.comparison import run_comparison, trajectory_seed
from nir_search.config import ROOT, ComparisonConfig, load_config
from nir_search.tree_source import check_compatible, load_tree
from nir_stage2.tree import TreeValidationError

TREE = ROOT / "data/stage2/trees/routerai-qwen38-main-era-v2-001"


def test_default_config():
    settings = load_config("config/search.toml")
    assert settings.trees == (TREE,)
    assert settings.budgets == (5, 10, 20)
    assert settings.seeds == tuple(range(1000))
    assert settings.epsilon == 0.1 and settings.c_puct == 1


@pytest.mark.parametrize(
    "before,after",
    [
        ("budgets = [5, 10, 20]", "budgets = [10, 5]"),
        ("budgets = [5, 10, 20]", "budgets = [true]"),
        ("budgets = [5, 10, 20]", "budgets = []"),
        ("seed_stop = 1000", "seed_stop = 0"),
        ("seed_start = 0", "seed_start = true"),
        ("epsilon = 0.1", "epsilon = nan"),
        ("epsilon = 0.1", "epsilon = 2"),
        ("c_puct = 1.0", "c_puct = -1"),
        ('"random", "greedy", "epsilon_greedy", "futs"', '"unknown"'),
        ('"random", "greedy", "epsilon_greedy", "futs"', '"random", "random"'),
    ],
)
def test_rejects_bad_config(tmp_path, before, after):
    path = tmp_path / "search.toml"
    path.write_text((ROOT / "config/search.toml").read_text().replace(before, after))
    with pytest.raises(ValueError):
        load_config(path)


def test_manifest_tampering_is_rejected(tmp_path):
    copy = tmp_path / "tree"
    shutil.copytree(TREE, copy)
    path = copy / "nodes/n001/validation.json"
    result = json.loads(path.read_text())
    result.update(mae=42.0, score=-42.0)
    path.write_text(json.dumps(result))
    with pytest.raises(TreeValidationError):
        load_tree(copy)


def test_existing_pilot_schema_is_supported():
    pilot = load_tree(ROOT / "data/stage2/trees/qwen-era-v2-001")
    assert pilot.branch_factor == 3 and pilot.max_depth == 2
    assert len(pilot.nodes) == 13


@pytest.mark.parametrize("bad_mae", [float("nan"), float("inf"), -1.0, True])
def test_extra_numeric_validation(monkeypatch, bad_mae):
    from nir_search import tree_source

    original = tree_source.read_json
    monkeypatch.setattr(
        tree_source,
        "validate_tree",
        lambda path: json.loads((path / "tree.json").read_text()),
    )

    def corrupted(path):
        data = original(path)
        if path.parent.name == "n001":
            data.update(mae=bad_mae, score=-bad_mae)
        return data

    monkeypatch.setattr(tree_source, "read_json", corrupted)
    with pytest.raises(ValueError, match="invalid successful"):
        load_tree(TREE)


def test_requires_frozen_input(monkeypatch):
    from nir_search import tree_source

    monkeypatch.setattr(tree_source, "validate_tree", lambda path: {"frozen": False})
    with pytest.raises(ValueError, match="frozen"):
        load_tree(TREE)


def test_compatibility(small_tree):
    check_compatible((small_tree, replace(small_tree, tree_id="second")))
    for trees in (
        (),
        (small_tree, small_tree),
        (
            small_tree,
            replace(
                small_tree, tree_id="second", provenance={"generator": "different"}
            ),
        ),
    ):
        with pytest.raises(ValueError):
            check_compatible(trees)


def test_repeatable_real_frozen_tree_comparison_and_policy_order(tmp_path):
    config = replace(load_config("config/search.toml"), seeds=(0, 1, 2))
    first = run_comparison(
        config, experiment_id="first", artifact_root=tmp_path, progress=lambda s: None
    )
    second = run_comparison(
        config, experiment_id="second", artifact_root=tmp_path, progress=lambda s: None
    )
    for filename in ("trajectories.jsonl", "runs.csv", "summary.csv"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    reversed_run = run_comparison(
        replace(config, policies=tuple(reversed(config.policies))),
        experiment_id="reversed",
        artifact_root=tmp_path,
        progress=lambda s: None,
    )

    def trajectories(directory):
        return {
            (r["policy"], r["seed"]): r
            for r in map(
                json.loads, (directory / "trajectories.jsonl").read_text().splitlines()
            )
        }

    assert trajectories(first) == trajectories(reversed_run)
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["status"] == "COMPLETE"
    assert manifest["trajectory_count"] == 8
    assert len(manifest["trees"][0]["manifest_sha256"]) == 64
    rows = list(csv.DictReader((first / "runs.csv").open()))
    assert len(rows) == 24
    assert all(int(row["actual_budget"]) == int(row["budget"]) for row in rows)
    assert len([r for r in rows if r["policy"] == "greedy"]) == 3
    assert (first / "report.md").is_file()
    with pytest.raises(FileExistsError):
        run_comparison(config, experiment_id="first", artifact_root=tmp_path)
    with pytest.raises(ValueError, match="unsafe"):
        run_comparison(config, experiment_id="../escape", artifact_root=tmp_path)


def test_seed_is_stable_and_separates_runs():
    assert trajectory_seed("fixture", "random", 2) == trajectory_seed(
        "fixture", "random", 2
    )
    assert (
        len(
            {
                trajectory_seed(t, p, s)
                for t in ("a", "b")
                for p in ("random", "epsilon_greedy")
                for s in (0, 1)
            }
        )
        == 8
    )


def test_failure_marks_manifest_and_preserves_partial_artifacts(
    tmp_path, monkeypatch, small_tree
):
    from nir_search import comparison

    monkeypatch.setattr(comparison, "load_tree", lambda p: small_tree)

    def fail(*args, **kwargs):
        raise ValueError("simulated fault")

    monkeypatch.setattr(comparison, "simulate", fail)
    config = ComparisonConfig((Path("fixture"),), ("greedy",), (5,), (0,))
    with pytest.raises(ValueError, match="simulated fault"):
        run_comparison(config, experiment_id="failure", artifact_root=tmp_path)
    manifest = json.loads((tmp_path / "failure/manifest.json").read_text())
    assert manifest["status"] == "FAILED"
    assert manifest["error_type"] == "ValueError"
