from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nir_stage0.config import LLMConfig
from nir_stage2.config import Stage2Config, TreeSettings
from nir_stage2.pipeline import BASELINE_MAE, build_pilot
from nir_stage2.tree import (
    TreeValidationError,
    expected_schedule,
    freeze_tree,
    validate_tree,
)


def _config(tmp_path: Path) -> Stage2Config:
    return Stage2Config(
        llm=LLMConfig(
            lite_llm_token="fixture-token",
            server_address="https://fixture.invalid/v1",
            llm_model="qwen3.8-27b",
            max_tokens=4096,
            aide_max_tokens=32768,
            temperature=0.7,
            reasoning_effort="low",
            request_timeout=300,
            executor_image="fixture-image",
        ),
        tree=TreeSettings(3, 2, "validation", "mae", 3),
        settings_path=tmp_path / "stage2.toml",
    )


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        index = len(self.calls)
        self.calls.append(kwargs)
        if index == 0:
            content = "This response deliberately has no code block."
        else:
            content = (
                "Use a deterministic persistence forecast.\n"
                "```python\n"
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
    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


class FakeEvaluator:
    def __init__(self):
        self.calls = []

    def __call__(self, program, dataset, *, image, artifact_root):
        self.calls.append(Path(program))
        mae = BASELINE_MAE if Path(program).parent.name == "n000" else 1000.0
        report = {
            "status": "PASS",
            "mae": mae,
            "total_weeks": 35,
            "successful_weeks": 35,
            "error_weeks": 0,
            "folds": [{"execution_seconds": 0.01} for _ in range(35)],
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
    assert len(evaluator.calls) == 12  # root + 11 parseable candidates
    assert tree["nodes"][1]["status"] == "GENERATION_ERROR"
    assert [node["operator"] for node in tree["nodes"][4:7]] == ["debug"] * 3
    assert (
        "deliberately has no code block"
        in (run_dir / "nodes/n004/prompt.md").read_text()
    )
    assert (
        "No valid candidate program was extracted"
        not in (run_dir / "nodes/n004/prompt.md").read_text()
    )
    assert tree["pilot_status"] == "PASS"
    assert (
        json.loads((run_dir / "nodes/n002/validation.json").read_text())["score"]
        == -1000.0
    )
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
        "lite_llm_token=fixture-token\nserver_address=https://fixture.invalid/v1\n"
    )
    response = run_dir / "nodes/n002/response.md"
    response.write_text(response.read_text() + "\nfixture-token\n")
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
