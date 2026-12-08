import csv
import json
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from nir_stage1.prepare import load_verified_dataset
from nir_stage2 import planning, prompt_comparison as comparison
from nir_stage2.config import PROMPT_REVISIONS, load_prompt_settings
from nir_stage2.pipeline import BuildInfrastructureError, build_tree
from nir_stage2.planner_prompts import build_planner_prompt
from nir_stage2.prompts import build_data_overview
from nir_stage2.tree import atomic_write_json, read_json, validate_tree

from test_planning import Client, Evaluator, config, packet


@pytest.mark.parametrize("revision", PROMPT_REVISIONS)
def test_mini_tree_revision(tmp_path, revision):
    cfg = config(tmp_path, depth=2)
    cfg = replace(cfg, prompt=replace(cfg.prompt, revision=revision))
    client = Client()
    tree_id = comparison.mini_directory(tmp_path, revision).name
    kwargs = dict(
        tree_id=tree_id,
        artifact_root=tmp_path,
        client=client,
        evaluator=Evaluator(),
    )
    tree, path = build_tree(cfg, **kwargs)
    assert tree["prompt"]["revision"] == revision
    assert len(validate_tree(path)["nodes"]) == 7
    assert len(client.plans) == 3
    assert len(client.calls) == 9
    if revision == "current":
        tree["prompt"].pop("revision")
        atomic_write_json(path / "tree.json", tree)
    build_tree(cfg, **kwargs)
    assert len(client.calls) == 9
    other = "revised" if revision in {"current", "flexible"} else "current"
    with pytest.raises(BuildInfrastructureError, match="template|revision"):
        build_tree(replace(cfg, prompt=replace(cfg.prompt, revision=other)), **kwargs)
    summary = comparison._mini_summary(path, revision)
    assert summary["first_pass_plans"] == 3
    assert summary["successful"] == summary["unique_vectors"] == 6


def test_mini_profiles_share_experiment_settings():
    profiles = []
    for revision in PROMPT_REVISIONS:
        path = Path(f"config/stage2/prompt-{revision}-mini.toml")
        assert load_prompt_settings(path).revision == revision
        with path.open("rb") as file:
            profile = tomllib.load(file)
        assert profile["tree"]["max_depth"] == profile["tree"]["branch_factor"] == 2
        profile["prompt"].pop("revision")
        for key in ("llm_workers", "docker_workers"):
            assert profile["runtime"].pop(key, 1) == (2 if revision == "flexible" else 1)
        profiles.append(profile)
    assert all(profile == profiles[0] for profile in profiles)


@pytest.mark.parametrize("count", [1, 3])
def test_flexible_planner_gets_packet_size_from_tree(count):
    instructions = planning.planner_instruction("flexible")
    overview = build_data_overview(load_verified_dataset())
    prompt = build_planner_prompt(
        overview=overview,
        parent_code="return last_value",
        parent_response="",
        validation={"status": "PASS"},
        history=[],
        count=count,
        instruction=instructions,
    )
    assert f"\n\nK = {count}\n\n" in prompt
    assert "K=2" not in instructions
    assert (
        len(planning.parse_directions(packet(count), count=count, parent_id="n000"))
        == count
    )
    with pytest.raises(ValueError, match=f"exactly {count}"):
        planning.parse_directions(packet(2), count=count, parent_id="n000")


@pytest.mark.parametrize(
    "directions",
    [
        (
            "Refine last-value forecast with short trend",
            "Refine last-value forecast with median",
        ),
        (
            "Replace forecast with linear regression",
            "Replace forecast with seasonal smoothing",
        ),
        (
            "Refine last-value forecast with calendar weight",
            "Replace forecast with fitted seasonal model",
        ),
    ],
)
def test_flexible_tree_accepts_any_mix_of_directions(tmp_path, directions):
    cfg = config(tmp_path)
    cfg = replace(cfg, prompt=replace(cfg.prompt, revision="flexible"))
    response = json.loads(packet())
    for direction, title in zip(response["directions"], directions, strict=True):
        direction["title"] = title
    client = Client()
    client.planner_response = json.dumps(response)
    tree, directory = build_tree(
        cfg,
        tree_id="flexible-mix",
        artifact_root=tmp_path,
        client=client,
        evaluator=Evaluator(),
        progress=lambda _: None,
    )
    assert tree["summary"]["successful_candidates"] == 2
    assert len(client.plans) == 1
    assert validate_tree(directory)["pilot_status"] == "PASS"
    for node, title in zip(tree["nodes"][1:], directions, strict=True):
        folder = directory / "nodes" / node["node_id"]
        generation = read_json(folder / "generation.json")
        assert generation["direction"]["title"] == title
        prompt = (folder / "prompt.md").read_text()
        assert title in prompt
        assert "replace the relevant prediction logic" in prompt


def test_flexible_report_pairs_with_existing_revised_mini(tmp_path, monkeypatch):
    pair = comparison.FLEXIBLE_REVISIONS
    output = tmp_path / "prompt-comparison-flexible"
    runs = tmp_path / "runs"
    monkeypatch.setitem(comparison.REPORT_OUTPUTS, pair, output)
    for revision in pair:
        cfg = config(tmp_path, depth=2)
        cfg = replace(cfg, prompt=replace(cfg.prompt, revision=revision))
        tree_id = f"routerai-qwen38-prompt-{revision}-mini-001"
        build_tree(
            cfg,
            tree_id=tree_id,
            artifact_root=runs,
            client=Client(),
            evaluator=Evaluator(),
            progress=lambda _: None,
        )

    report = comparison.write_report(runs=runs, revisions=pair)
    assert report == output / "report.md"
    content = report.read_text()
    assert "Контроль — сохранённое дерево revised-mini-001" in content
    assert "| Статус | PASS | PASS |" in content
    assert "| Учтённые запросы | 3 | 3 |" in content
    assert "Фиксированные примеры" not in content
    assert "смена подхода" in content
    csv_path = output / "review.csv"
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames
    assert len(rows) == 18 and all(row["scope"] == "mini" for row in rows)
    rows[-1]["notes"] = "Example where the main forecasting mechanism is active"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    comparison.write_report(runs=runs, revisions=pair)
    with csv_path.open(newline="") as file:
        assert list(csv.DictReader(file))[-1]["notes"] == rows[-1]["notes"]


def test_replay_frozen_contexts_and_reporting(tmp_path):
    class ReplayClient(Client):
        truncated = False

        def create(self, **kwargs):
            result = super().create(**kwargs)
            if kwargs.get("response_format") and not self.truncated:
                self.truncated = True
                result.choices[0].finish_reason = "length"
            return result

    client = ReplayClient()
    evaluated = []

    def evaluator(program, dataset, *, image, artifact_root):
        evaluated.append(program)
        return Evaluator()(
            program.parent.parent / "n000" / "candidate.py",
            dataset,
            image=image,
            artifact_root=artifact_root,
        )

    cfg = config(tmp_path)
    output = tmp_path / "fixed"
    assert comparison.replay(cfg, output=output, client=client, evaluator=evaluator)
    assert len(evaluated) == 6
    assert len(client.calls) == 13
    for node in comparison.PLANNER_CASES:
        case = f"nodes/{node}/planning/attempts/0001/prompt.md"
        control = (output / "current" / case).read_text()
        assert control == (comparison.SOURCE / case).read_text()
        revised = (output / "revised" / case).read_text()
        assert control.split("\n\nK = ", 1)[1] == revised.split("\n\nK = ", 1)[1]
    for node in comparison.GENERATOR_CASES:
        original = comparison.SOURCE / "nodes" / node / "prompt.md"
        control = (output / "current" / "generator" / node / "prompt.md").read_text()
        revised = (output / "revised" / "generator" / node / "prompt.md").read_text()
        assert control == original.read_text()
        assert (
            control.split("# Response format")[0]
            == revised.split("# Response format")[0]
        )
    attempt = output / "current/nodes/n022/planning/comparison.json"
    assert [a["finish_reason"] for a in read_json(attempt)["attempts"]] == [
        "length",
        "stop",
    ]
    assert comparison.replay(cfg, output=output, client=client, evaluator=evaluator)
    assert len(evaluated) == 6 and len(client.calls) == 13
    report = comparison.write_report(tmp_path, tmp_path / "runs")
    assert "| n022 | current | PASS | length, stop |" in report.read_text()
    assert "| Статус | NOT_RUN | NOT_RUN |" in report.read_text()
    assert str(cfg.llm.base_url) not in (output / "manifest.json").read_text()


def test_followup_replays_same_trend_context_and_keeps_pairs_separate(tmp_path):
    cfg = config(tmp_path, depth=2)
    revised = replace(cfg, prompt=replace(cfg.prompt, revision="revised"))
    runs = tmp_path / "runs"
    historical = comparison.mini_directory(runs, "revised")
    build_tree(
        revised,
        tree_id=historical.name,
        artifact_root=runs,
        client=Client(),
        evaluator=Evaluator(),
        progress=lambda _: None,
    )
    pair = comparison.FOLLOWUP_REVISIONS
    client = Client()
    checks = []

    def evaluator(program, dataset, *, image, artifact_root):
        return Evaluator()(
            program.parent.parent / "n000" / "candidate.py",
            dataset,
            image=image,
            artifact_root=artifact_root,
        )

    def probe(node, code, *, image):
        checks.append((node, image))
        return {"status": "PASS", "prediction": 100.0}

    output = tmp_path / "pair"
    args = dict(
        output=output / "fixed",
        runs=runs,
        revisions=pair,
        client=client,
        probe=probe,
        evaluator=evaluator,
    )
    assert comparison.replay(cfg, **args)
    assert len(client.calls) == 14
    assert {node for node, _ in checks} == {"n017", "n048", "n002"}
    assert len(checks) == 6
    prompts = [
        (output / "fixed" / r / "generator/n002/prompt.md").read_text() for r in pair
    ]
    assert prompts[0] == (historical / "nodes/n002/prompt.md").read_text()
    assert (
        prompts[0].split("# Response format")[0]
        == prompts[1].split("# Response format")[0]
    )
    assert prompts[0] != prompts[1]
    assert comparison.replay(cfg, **args)
    assert len(checks) == 6 and len(client.calls) == 14
    report = comparison.write_report(output, runs, pair).read_text()
    assert "| Метрика | revised | revised-v2 |" in report
    assert "| Статус | NOT_RUN | NOT_RUN |" in report  # The first-pair mini is ignored.
    assert report.count("| n002 | revised-v2 | PASS |") >= 2
    with pytest.raises(ValueError, match="different revision pair"):
        comparison.write_report(output, runs)
