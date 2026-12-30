from dataclasses import replace
from itertools import product
from random import Random
from statistics import mean

import pandas as pd
import pytest

from nir_search import stage7_series as series
from nir_search.models import ObservedNode, SearchState
from nir_search.policies import make_policy
from nir_search.simulator import simulate
from nir_search.stage7 import PILOT, exact_gain


def state(losses):
    """Three probes then a chain below the best probe, in discovery order."""
    nodes = []
    for i, mae in enumerate([10, *losses]):
        depth = 0 if i == 0 else max(1, i - 2)
        parent = None if i == 0 else "0" if i <= 3 else "2" if i == 4 else str(i - 1)
        used = (
            min(3, len(losses))
            if i == 0
            else int(i == 2 and len(losses) >= 4 or 4 <= i < len(losses))
        )
        nodes.append(
            ObservedNode(
                str(i),
                parent,
                depth,
                "PASS" if mae is not None else "ERROR",
                mae,
                -mae if mae is not None else None,
                i,
                revealed_children=used,
            )
        )
    return SearchState(tuple(nodes), 2, 5, 3, 20)


def choose(name, losses):
    return make_policy(name).select_parent(state(losses), Random(0))


def test_root_switch_charges_probes_and_commits():
    assert choose("full_switch", [9]) == "0"
    assert choose("early", [9]) == "1"
    assert choose("best_branch", [10, None]) == "0"
    assert choose("best_branch", [None, 11, 11]) == "2"
    assert choose("early", [None, 11, 11]) == "1"
    assert choose("best_branch", [12, 11, 13, 16]) == "4"
    assert choose("best_branch", [12, 11, 13, 8, 16]) == "5"
    assert choose("best_temporary", [12, 11, 13, 8, 16]) == "4"
    assert choose("best_branch", [12, 9, 13, 16]) == "2"
    assert choose("probe_greedy", [12, 11, 13, 16]) == "2"
    assert choose("probe_dfs", [12, 9, 13]) == "1"


@pytest.mark.parametrize("name", PILOT)
def test_exact_matches_all_orderings_of_fixture(small_tree, name):
    results = []
    for flags in product([False, True], repeat=3):
        nodes = dict(small_tree.nodes)
        for nid, flip in zip(("n000", "n001", "n002"), flags, strict=True):
            if flip:
                nodes[nid] = replace(nodes[nid], children=nodes[nid].children[::-1])
        tree = replace(small_tree, nodes=nodes)
        events = simulate(tree, make_policy(name), budget=3, rng=Random(0))["events"]
        assert len(events) == 4
        results.append(100 * (1 - events[-1]["best_mae"] / 10))
    assert exact_gain(small_tree, name, 3) == pytest.approx(mean(results))


def test_selection_rejects_lost_pairs_and_preserves_frequency(
    monkeypatch, small_tree, tmp_path
):
    monkeypatch.setattr(series, "ORDERS", 2)
    monkeypatch.setattr(series, "ROOT", tmp_path)
    monkeypatch.setattr(series, "TREES", tmp_path)
    for node in ("n000", "n003"):
        path = tmp_path / "fixture" / "nodes" / node
        path.mkdir(parents=True)
        (path / "candidate.py").write_text(node)
    trees = {"fixture": ("mock", small_tree)}
    policies = ["best_branch", "greedy"]
    records = [
        dict(
            tree_id="fixture",
            region="mock",
            order=order,
            step=step,
            policy=name,
            best="n003",
            mae=1.0,
        )
        for name, order, step in product(policies, range(-1, 2), series.BUDGETS)
    ]
    paths = pd.DataFrame(records)
    selected, programs = series.selection(paths, trees, policies)
    assert len(selected) == 18 and len(programs) == 2
    assert selected.program_sha256.nunique() == 1
    with pytest.raises(ValueError, match="coverage"):
        series.selection(paths.iloc[:-1], trees, policies)
    paths.loc[0, "mae"] = 0
    with pytest.raises(ValueError, match="score"):
        series.selection(paths, trees, policies)


def test_failed_forecast_and_repeated_choices(tmp_path):
    choices = pd.DataFrame(
        [
            dict(
                tree_id="t",
                region="mock",
                policy=policy,
                order=i,
                step=5,
                program_sha256=code,
            )
            for policy, codes in [("best_branch", "aab"), ("greedy", "bbb")]
            for i, code in enumerate(codes)
        ]
    )
    scores = pd.DataFrame(
        [
            dict(region="mock", program_sha256=code, test_mae=mae, status=status)
            for code, mae, status in [("a", 4, "PASS"), ("b", None, "ERROR")]
        ]
    )
    series.summarize_test(choices, scores, {"mock": 10}, "best_branch", tmp_path)
    row = pd.read_csv(tmp_path / "tree.csv").set_index("policy").loc["best_branch"]
    assert row.success == pytest.approx(2 / 3)
    assert row.test_mae == 4 and row.fallback_mae == 6
    assert row.gain == 40
    with pytest.raises(ValueError, match="Missing"):
        series.summarize_test(
            choices, scores.iloc[:1], {"mock": 10}, "best_branch", tmp_path
        )


def test_series_preflight_local_only(monkeypatch, tmp_path):
    monkeypatch.setattr(series, "image_id", lambda: "fixture")
    env = tmp_path / ".env"
    env.write_text("lite_llm_token=unused\nserver_address=https://fixture.invalid/v1\n")
    spec = series.protocol()
    configs = series.preflight(spec, env)
    assert set(configs) == {"texas", "florida", "illinois"}
    for region, cfg in configs.items():
        assert list(spec["trees"].values()).count(region) == 2
        assert cfg.tree.root_width == 3 and cfg.tree.max_depth == 5
        assert cfg.llm.llm_model == "qwen3.8-27b"
    monkeypatch.setattr(series, "PROTOCOL", tmp_path / "spec.json")
    spec["inputs"]["scripts/stage1/baseline.py"] = "mismatch"
    series.atomic_write_json(series.PROTOCOL, spec)
    with pytest.raises(ValueError, match="Protocol input"):
        series.protocol()


def test_synthetic_weekly_join_and_checkpoint_guard(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from nir_stage2.tree import sha256_file

    validation = tmp_path / "validation"
    validation.mkdir()
    monkeypatch.setattr(series, "VALIDATION", validation)
    monkeypatch.setattr(series, "WORK", tmp_path)
    monkeypatch.setattr(series, "check_selection", lambda spec: None)
    monkeypatch.setattr(series, "image_id", lambda: "synthetic-image")
    (validation / "selection.json").write_text("{}")
    path = "scripts/stage1/baseline.py"
    digest = sha256_file(series.ROOT / path)
    ident = dict(region="mock", program_sha256=digest)
    pd.DataFrame([dict(**ident, program=path)]).to_csv(
        validation / "programs.csv", index=False
    )
    pd.DataFrame(
        [
            dict(**ident, policy=p, tree_id="fixture", step=5, order=0)
            for p in ("best_branch", "greedy")
        ]
    ).to_csv(validation / "choices.csv.gz", index=False)
    weeks = [
        SimpleNamespace(target_end_date=i, truth=7, history=[(0, 2)]) for i in range(35)
    ]
    monkeypatch.setattr(
        series, "dataset", lambda loc: SimpleNamespace(folds=lambda split: weeks)
    )
    monkeypatch.setattr(series, "forecast_manual_ridge", lambda fold: 6)

    def fake_program(path, data, *, split, checkpoint, **kwargs):
        assert checkpoint and split == "test"
        return (
            dict(
                program_sha256=digest,
                total_weeks=35,
                successful_weeks=35,
                status="PASS",
                mae=5,
                folds=[
                    dict(
                        target_end_date=f.target_end_date,
                        program_sha256=digest,
                        location="mock",
                        prediction=2,
                    )
                    for f in data.folds(split)
                ],
            ),
            None,
        )

    monkeypatch.setattr(series, "evaluate_program", fake_program)
    spec = dict(candidate="best_branch", locations={"mock": "mock"})
    series.evaluate(spec, 1)
    assert len(pd.read_csv(tmp_path / "test/weeks.csv.gz")) == 35
    assert pd.read_csv(tmp_path / "test/baselines.csv").ridge_gain[0] == pytest.approx(
        80
    )
    monkeypatch.setattr(series, "image_id", lambda: "different")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        series.evaluate(spec, 1)
