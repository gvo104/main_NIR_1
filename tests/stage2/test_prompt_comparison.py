from dataclasses import replace
from pathlib import Path
import tomllib

from nir_stage2.config import PROMPT_REVISIONS

import pytest

from nir_stage2 import prompt_comparison as comparison
from nir_stage2.config import load_prompt_settings
from nir_stage2.pipeline import BuildInfrastructureError, build_tree
from nir_stage2.tree import atomic_write_json, read_json, validate_tree

from test_planning import Client, Evaluator, config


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
    other = "revised" if revision == "current" else "current"
    with pytest.raises(BuildInfrastructureError, match="template|revision"):
        build_tree(replace(cfg, prompt=replace(cfg.prompt, revision=other)), **kwargs)
    summary = comparison._mini_summary(path, revision)
    assert summary["first_pass_plans"] == 3
    assert summary["successful"] == summary["unique_vectors"] == 6


def test_mini_profiles_differ_only_in_revision():
    profiles = []
    for revision in PROMPT_REVISIONS:
        path = Path(f"config/stage2/prompt-{revision}-mini.toml")
        assert load_prompt_settings(path).revision == revision
        with path.open("rb") as file:
            profile = tomllib.load(file)
        assert profile["tree"]["max_depth"] == profile["tree"]["branch_factor"] == 2
        profile["prompt"].pop("revision")
        profiles.append(profile)
    assert profiles[0] == profiles[1] == profiles[2]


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
