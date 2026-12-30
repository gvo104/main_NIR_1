"""Check stage 8 against the simulator on a small, exhaustively ordered tree."""

from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from random import Random
import sys

import pandas as pd
import pytest

from nir_search.policies import make_policy
from nir_search.simulator import simulate
from nir_stage2.resources import RequestUsage
from nir_stage2.tree import atomic_write_json, sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/search"))
from stage8_search import POLICIES, exact_paths, summaries, KEY
from stage8 import retry_interrupted, checked, IMAGE
from stage8_report import join_scores


@pytest.mark.parametrize("name", POLICIES)
def test_exact_distribution_and_costs(small_tree, name):
    tree = replace(
        small_tree,
        planning_usage={
            "n000": (RequestUsage(),) * 2,
            "n001": (RequestUsage(),) * 3,
            "n002": (RequestUsage(),),
        },
        generation_usage={
            n: (RequestUsage(),) for n in small_tree.nodes if n != "n000"
        },
    )
    steps = (1, 2, 3)
    caps = (1, 2, 3, 4, 5, 6, 7)
    expected = defaultdict(float)
    for flags in product([False, True], repeat=3):
        nodes = dict(tree.nodes)
        for nid, flip in zip(("n000", "n001", "n002"), flags, strict=True):
            if flip:
                nodes[nid] = replace(nodes[nid], children=nodes[nid].children[::-1])
        events = simulate(
            replace(tree, nodes=nodes), make_policy(name), budget=6, rng=Random(0)
        )["events"]
        for unit, budgets in [("reveals", steps), ("requests", caps)]:
            for budget in budgets:
                event = (
                    events[budget]
                    if unit == "reveals"
                    else max(
                        (
                            e
                            for e in events
                            if e["resources"]["total"]["requests"] <= budget
                        ),
                        key=lambda e: e["step"],
                    )
                )
                expected[
                    unit,
                    budget,
                    event["best_node_id"],
                    event["step"],
                    event["resources"]["total"]["requests"],
                ] += (
                    1 / 8
                )
    actual = defaultdict(float)
    for row in exact_paths(tree, name, steps=steps, caps=caps):
        actual[
            row["unit"], row["budget"], row["node"], row["reveals"], row["requests"]
        ] += row["probability"]
    assert dict(actual) == pytest.approx(dict(expected))


def test_hidden_scores_and_first_tie(small_tree):
    nodes = dict(small_tree.nodes)
    for n in ("n001", "n002"):
        nodes[n] = replace(nodes[n], mae=9.0, score=-9.0, status="PASS")
    tree = replace(small_tree, nodes=nodes)
    results = list(exact_paths(tree, "greedy", steps=(1,)))
    assert {r["node"]: r["probability"] for r in results} == {"n001": 0.5, "n002": 0.5}
    assert all(r["deep"] == "n000" for r in results)
    nodes["n003"] = replace(nodes["n003"], mae=1000.0, score=-1000.0)
    assert (
        list(exact_paths(replace(tree, nodes=nodes), "greedy", steps=(1,))) == results
    )


def test_incomplete_coverage_is_not_renormalized():
    meta = dict(zip(KEY, ["new", "r", "t", "original", "exact", "reveals", 5, "dfs"]))
    choices = pd.DataFrame(
        [
            dict(
                **meta,
                program_sha256=n,
                probability=0.5,
                hits=0,
                root_gain=0,
                baseline=10,
                mae=5,
                deep_mae=5,
                requests=10,
                reveals=5,
            )
            for n in ("a", "b")
        ]
    )
    scores = pd.DataFrame(
        [
            dict(
                region="r",
                program_sha256="a",
                test=50,
                last28=30,
                test_mae=5,
                successful=35,
            )
        ]
    )
    result, _ = join_scores(choices, scores)
    assert result.missing_probability.item() == 0.5
    assert pd.isna(result.test.item())


def test_decomposition_and_region_omission():
    rows = []
    for region, g, d in [("a", 9, 1), ("b", 1, 7)]:
        rows.append(
            dict(
                series="new",
                region=region,
                scenario="original",
                mode="exact",
                unit="reveals",
                budget=5,
                greedy=g,
                dfs=d,
                oracle=max(g, d),
                signal=g,
                early=4,
                best_branch=6,
                test_greedy=1,
                test_dfs=10,
                test_best_branch=5,
            )
        )
    result = summaries(pd.DataFrame(rows)).set_index("omit")
    assert result.loc["none", "fixed"] == "greedy"
    assert result.loc["a", "fixed"] == "dfs"
    assert result.loc["none", "test_vs_fixed"] == 4
    assert not result.loc["none", "stable_vs_fixed"]
    assert (result.O - result.A).tolist() == pytest.approx(
        (result.signal_loss + result.probe_loss + result.branch_loss).tolist()
    )


def test_interrupted_week_and_manifest(tmp_path):
    weeks = tmp_path / "weeks"
    weeks.mkdir()
    for date, status in [("a", 130), ("b", 1)]:
        folder = tmp_path / "folds" / date
        folder.mkdir(parents=True)
        (folder / "stdout_stderr.txt").write_text(
            f"Container exited with status {status}."
        )
        atomic_write_json(
            weeks / (date + ".json"), dict(error_type="ContainerExecutionError")
        )
    retry_interrupted(tmp_path)
    assert (weeks / "a.interrupted").exists() and (weeks / "b.json").exists()
    archive = tmp_path / "archive"
    archive.write_text("verified")
    atomic_write_json(
        tmp_path / "selection.json",
        dict(files={"archive": sha256_file(archive)}, inputs={}, image=IMAGE),
    )
    checked(tmp_path)
    archive.write_text("modified")
    with pytest.raises(ValueError, match="archive"):
        checked(tmp_path)
