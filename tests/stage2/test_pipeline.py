from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from nir_stage0.config import LLMConfig
from nir_stage2.analysis import analyze_tree
from nir_stage2.config import PromptSettings, Stage2Config, TreeSettings
from nir_stage2.pipeline import (
    BASELINE_MAE,
    BuildInfrastructureError,
    build_pilot,
    build_tree,
)
from nir_stage2.tree import (
    TreeValidationError,
    expected_schedule,
    freeze_tree,
    validate_tree,
)


def _config(
    tmp_path: Path, *, branch_factor: int = 3, max_depth: int = 2
) -> Stage2Config:
    return Stage2Config(
        llm=LLMConfig(
            api_token="fixture-token",
            base_url="https://fixture.invalid/v1",
            llm_model="qwen3.8-27b",
            max_tokens=4096,
            aide_max_tokens=32768,
            temperature=0.7,
            reasoning_effort="low",
            request_timeout=300,
            executor_image="fixture-image",
        ),
        prompt=PromptSettings("era-v2"),
        tree=TreeSettings(branch_factor, max_depth, "validation", "mae", 3),
        settings_path=tmp_path / "stage2.toml",
    )


class FakeCompletions:
    def __init__(self, *, invalid_first: bool = False):
        self.calls = []
        self.invalid_first = invalid_first

    def create(self, **kwargs):
        index = len(self.calls)
        self.calls.append(kwargs)
        if self.invalid_first and index == 0:
            content = "This response deliberately has no code block."
        else:
            content = (
                "```python\n"
                '"""Use a deterministic persistence forecast."""\n'
                "import json\n"
                "from pathlib import Path\n"
                "Path('working/prediction.json').write_text(json.dumps({'prediction': 1}))\n"
                "```"
            )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content, reasoning_content=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
            model="served-qwen",
        )


class FakeClient:
    def __init__(self, *, invalid_first: bool = False):
        self.completions = FakeCompletions(invalid_first=invalid_first)
        self.chat = SimpleNamespace(completions=self.completions)


class FakeEvaluator:
    def __init__(self):
        self.calls = []

    def __call__(self, program, dataset, *, image, artifact_root):
        self.calls.append(Path(program))
        node_id = Path(program).parent.name
        node_number = int(node_id[1:])
        mae = BASELINE_MAE if node_id == "n000" else 1000.0 + node_number
        report = {
            "status": "PASS",
            "mae": mae,
            "total_weeks": 35,
            "successful_weeks": 35,
            "error_weeks": 0,
            "folds": [
                {"execution_seconds": 0.01, "prediction": float(node_number)}
                for _ in range(35)
            ],
        }
        return report, Path(artifact_root) / "report.json"


def test_expected_schedule_is_breadth_first():
    schedule = expected_schedule(3, 2)
    assert [item["node_id"] for item in schedule] == [
        f"n{index:03d}" for index in range(13)
    ]
    assert [item["parent_id"] for item in schedule[4:7]] == ["n001"] * 3
    assert [item["parent_id"] for item in schedule[7:10]] == ["n002"] * 3
    assert [item["parent_id"] for item in schedule[10:13]] == ["n003"] * 3


def test_expected_schedule_supports_binary_depth_five_tree():
    schedule = expected_schedule(2, 5)

    assert len(schedule) == 63
    assert [item["node_id"] for item in schedule] == [
        f"n{index:03d}" for index in range(63)
    ]
    assert [sum(item["depth"] == depth for item in schedule) for depth in range(6)] == [
        1,
        2,
        4,
        8,
        16,
        32,
    ]
    assert max(item["depth"] for item in schedule) == 5


def test_builds_and_validates_configurable_deep_tree(tmp_path):
    client = FakeClient()
    evaluator = FakeEvaluator()

    tree, run_dir = build_tree(
        _config(tmp_path, branch_factor=2, max_depth=5),
        tree_id="qwen-main-era-v2-001",
        artifact_root=tmp_path / "artifacts",
        client=client,
        evaluator=evaluator,
        progress=lambda message: None,
    )

    assert len(tree["nodes"]) == 63
    assert len(client.completions.calls) == 62
    assert len(evaluator.calls) == 63
    assert tree["limits"] == {
        "branch_factor": 2,
        "max_depth": 5,
        "maximum_nodes": 63,
    }
    assert tree["node_order"] == [f"n{index:03d}" for index in range(63)]
    assert validate_tree(run_dir, repo_root=tmp_path)["tree_id"] == tree["tree_id"]
    analysis = analyze_tree(run_dir, repo_root=tmp_path)
    assert analysis["successful_candidates"] == 62
    assert analysis["unique_prediction_vectors"] == 62
    assert analysis["successful_max_depth_by_root_subtree"] == {
        "n001": 16,
        "n002": 16,
    }
    assert analysis["diagnostic"]["status"] == "PASS"
    assert (run_dir / "analysis.json").is_file()
    frozen = freeze_tree(
        run_dir,
        destination_root=tmp_path / "data/stage2/trees",
        repo_root=tmp_path,
    )
    assert (frozen / "analysis.json").is_file()
    assert validate_tree(frozen, repo_root=tmp_path)["frozen"] is True


def test_builds_resumes_validates_and_freezes_pilot(tmp_path):
    client = FakeClient()
    evaluator = FakeEvaluator()
    progress = []
    tree, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-pilot-001",
        artifact_root=tmp_path / "artifacts",
        client=client,
        evaluator=evaluator,
        progress=progress.append,
    )

    assert len(tree["nodes"]) == 13
    assert len(client.completions.calls) == 12
    assert len(evaluator.calls) == 13
    assert all(node["status"] == "PASS" for node in tree["nodes"])
    assert [node["operator"] for node in tree["nodes"][4:7]] == ["improve"] * 3
    assert tree["pilot_status"] == "PASS"
    assert (
        json.loads((run_dir / "nodes/n002/validation.json").read_text())["score"]
        == -1002.0
    )
    assert tree["schema_version"] == 3
    assert tree["generator"]["provider"] == "litellm"
    assert tree["generator"]["reasoning_api"] == "flat"
    assert "comparison" not in tree["generator"]
    assert tree["prompt"]["profile"] == "era-v2"
    assert tree["nodes"][1]["sample_id"] == "n001"
    assert (run_dir / "data_overview.json").is_file()
    assert tree["readiness"]["status"] == "READY"
    assert tree["readiness"]["unique_first_level_prediction_vectors"] == 3
    assert tree["readiness"]["unique_candidate_prediction_vectors"] == 12
    generation = json.loads((run_dir / "nodes/n002/generation.json").read_text())
    assert generation["provider"] == "litellm"
    assert generation["reasoning_api"] == "flat"
    assert generation["reasoning_tokens"] is None
    assert "987654" not in (run_dir / "nodes/n002/prompt.md").read_text()
    validate_tree(run_dir, repo_root=tmp_path)

    resume_client = FakeClient()
    resume_evaluator = FakeEvaluator()
    resumed, _ = build_pilot(
        _config(tmp_path),
        tree_id="qwen-pilot-001",
        artifact_root=tmp_path / "artifacts",
        client=resume_client,
        evaluator=resume_evaluator,
        progress=lambda message: None,
    )
    assert resumed["summary"] == tree["summary"]
    assert resume_client.completions.calls == []
    assert resume_evaluator.calls == []

    frozen = freeze_tree(
        run_dir,
        destination_root=tmp_path / "data/stage2/trees",
        repo_root=tmp_path,
    )
    assert validate_tree(frozen, repo_root=tmp_path)["frozen"] is True
    assert not list(frozen.rglob("raw_generation.json"))
    assert not (frozen / "raw").exists()
    with pytest.raises(FileExistsError):
        freeze_tree(
            run_dir,
            destination_root=tmp_path / "data/stage2/trees",
            repo_root=tmp_path,
        )


def test_failed_parent_is_expanded_with_debug(tmp_path):
    tree, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-pilot-debug",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(invalid_first=True),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )

    assert tree["nodes"][1]["status"] == "GENERATION_ERROR"
    assert [node["operator"] for node in tree["nodes"][4:7]] == ["debug"] * 3
    debug_prompt = (run_dir / "nodes/n004/prompt.md").read_text()
    assert "deliberately has no code block" in debug_prompt
    assert "No valid candidate program was extracted" not in debug_prompt
    assert tree["readiness"]["status"] == "NEEDS_REVISION"
    validate_tree(run_dir, repo_root=tmp_path)


def test_routerai_provenance_excludes_endpoint_and_token(tmp_path):
    config = _config(tmp_path)
    config = replace(
        config,
        llm=replace(
            config.llm,
            provider="routerai",
            api_token="router-secret",
            base_url="https://routerai.ru/api/v1",
            reasoning_api="object",
        ),
    )
    tree, run_dir = build_pilot(
        config,
        tree_id="router-provenance",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )

    assert tree["generator"]["provider"] == "routerai"
    assert tree["generator"]["reasoning_api"] == "object"
    stored = b"\n".join(
        path.read_bytes() for path in run_dir.rglob("*") if path.is_file()
    )
    assert b"router-secret" not in stored
    assert b"https://routerai.ru/api/v1" not in stored
    validate_tree(run_dir, repo_root=tmp_path)


def test_validator_remains_compatible_with_schema_v1_tree(tmp_path):
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-schema-v1-fixture",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    tree_path = run_dir / "tree.json"
    tree = json.loads(tree_path.read_text())
    tree["schema_version"] = 1
    tree.pop("prompt")
    tree.pop("readiness")
    for node in tree["nodes"]:
        node.pop("sample_id")
    tree_path.write_text(json.dumps(tree))

    assert validate_tree(run_dir, repo_root=tmp_path)["schema_version"] == 1


def test_validator_remains_compatible_with_schema_v2_tree(tmp_path):
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-schema-v2-fixture",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    tree_path = run_dir / "tree.json"
    tree = json.loads(tree_path.read_text())
    tree["schema_version"] = 2
    tree_path.write_text(json.dumps(tree))

    assert validate_tree(run_dir, repo_root=tmp_path)["schema_version"] == 2


def test_resume_refuses_to_overwrite_changed_prompt_template(tmp_path):
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-checkpoint-template",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    template_path = run_dir / "prompt_template.md"
    template_path.write_text("tampered\n")

    with pytest.raises(BuildInfrastructureError, match="prompt template changed"):
        build_pilot(
            _config(tmp_path),
            tree_id="qwen-checkpoint-template",
            artifact_root=tmp_path / "artifacts",
            client=FakeClient(),
            evaluator=FakeEvaluator(),
            progress=lambda message: None,
        )
    assert template_path.read_text() == "tampered\n"


@pytest.mark.parametrize(
    "llm_changes",
    [
        {"provider": "routerai", "reasoning_api": "object"},
        {"llm_model": "another-model"},
        {"reasoning_api": "none"},
    ],
)
def test_resume_rejects_changed_generator_provenance(tmp_path, llm_changes):
    config = _config(tmp_path)
    build_pilot(
        config,
        tree_id="checkpoint-provenance",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    changed = replace(config, llm=replace(config.llm, **llm_changes))

    with pytest.raises(BuildInfrastructureError, match="generator"):
        build_pilot(
            changed,
            tree_id="checkpoint-provenance",
            artifact_root=tmp_path / "artifacts",
            client=FakeClient(),
            evaluator=FakeEvaluator(),
            progress=lambda message: None,
        )


def test_resume_rejects_changed_tree_limits(tmp_path):
    build_tree(
        _config(tmp_path),
        tree_id="checkpoint-tree-limits",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )

    with pytest.raises(BuildInfrastructureError, match="limits"):
        build_tree(
            _config(tmp_path, branch_factor=2, max_depth=5),
            tree_id="checkpoint-tree-limits",
            artifact_root=tmp_path / "artifacts",
            client=FakeClient(),
            evaluator=FakeEvaluator(),
            progress=lambda message: None,
        )


def test_validator_detects_tampering_and_secret_leak(tmp_path):
    client = FakeClient()
    evaluator = FakeEvaluator()
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-pilot-002",
        artifact_root=tmp_path / "artifacts",
        client=client,
        evaluator=evaluator,
        progress=lambda message: None,
    )
    candidate = run_dir / "nodes/n002/candidate.py"
    candidate.write_text(candidate.read_text() + "\n# changed\n")
    with pytest.raises(TreeValidationError, match="checksum"):
        validate_tree(run_dir, repo_root=tmp_path)

    # Restore from generation metadata only for the separate secret scan assertion.
    generation = json.loads((run_dir / "nodes/n002/generation.json").read_text())
    from nir_stage2.tree import sha256_file

    generation["code_sha256"] = sha256_file(candidate)
    (run_dir / "nodes/n002/generation.json").write_text(json.dumps(generation))
    (tmp_path / ".env").write_text(
        "router_ai_token=router-secret\n"
        "router_ai_adress=https://routerai.ru/api/v1\n"
    )
    response = run_dir / "nodes/n002/response.md"
    response.write_text(response.read_text() + "\nrouter-secret\n")
    generation["response_sha256"] = sha256_file(response)
    (run_dir / "nodes/n002/generation.json").write_text(json.dumps(generation))
    with pytest.raises(TreeValidationError, match="sensitive"):
        validate_tree(run_dir, repo_root=tmp_path)


def test_validator_rejects_test_metric(tmp_path):
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="qwen-pilot-003",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    validation_path = run_dir / "nodes/n002/validation.json"
    validation = json.loads(validation_path.read_text())
    validation["test_mae"] = 0
    validation_path.write_text(json.dumps(validation))
    with pytest.raises(TreeValidationError, match="test metric"):
        validate_tree(run_dir, repo_root=tmp_path)


def test_validator_detects_routerai_endpoint_leak(tmp_path):
    _, run_dir = build_pilot(
        _config(tmp_path),
        tree_id="router-endpoint-leak",
        artifact_root=tmp_path / "artifacts",
        client=FakeClient(),
        evaluator=FakeEvaluator(),
        progress=lambda message: None,
    )
    endpoint = "https://routerai.ru/api/v1"
    (tmp_path / ".env").write_text(
        f"router_ai_token=router-secret\nrouter_ai_address={endpoint}\n"
    )
    response = run_dir / "nodes/n002/response.md"
    response.write_text(response.read_text() + f"\n{endpoint}\n")
    generation_path = run_dir / "nodes/n002/generation.json"
    generation = json.loads(generation_path.read_text())
    from nir_stage2.tree import sha256_file

    generation["response_sha256"] = sha256_file(response)
    generation_path.write_text(json.dumps(generation))

    with pytest.raises(TreeValidationError, match="sensitive"):
        validate_tree(run_dir, repo_root=tmp_path)
