from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from aide.interpreter import ExecutionResult

from nir_stage1.data import VintageDataset
from nir_stage1.evaluate import (
    PredictionError,
    evaluate_validation,
    read_prediction,
    write_fold_inputs,
)


def _dataset() -> VintageDataset:
    validation_start = date(2024, 10, 5)
    test_start = date(2025, 10, 4)
    final_truth = {validation_start + timedelta(weeks=i): 5 for i in range(35)}
    final_truth.update({test_start + timedelta(weeks=i): 9 for i in range(35)})
    return VintageDataset(
        {
            date(2024, 9, 28): {date(2024, 9, 14): 2},
            date(2025, 9, 24): {date(2025, 9, 13): 4},
            date(2026, 11, 4): final_truth,
        }
    )


def test_workspace_has_only_released_inputs_and_no_truth(tmp_path):
    fold = _dataset().fold(date(2025, 10, 4))
    workspace = tmp_path / "workspace"

    write_fold_inputs(fold, workspace)

    files = sorted(
        str(path.relative_to(workspace))
        for path in workspace.rglob("*")
        if path.is_file()
    )
    assert files == ["input/history.csv", "input/task.json"]
    assert '"truth"' not in (workspace / "input/task.json").read_text()
    assert "2025-10-04" not in (workspace / "input/history.csv").read_text()
    assert "2025-09-13,4" in (workspace / "input/history.csv").read_text()


@pytest.mark.parametrize(
    "payload",
    [
        '{"prediction": -1}',
        '{"prediction": true}',
        '{"prediction": "5"}',
        '{"prediction": NaN}',
        '{"prediction": 5, "extra": 0}',
        "not-json",
    ],
)
def test_invalid_predictions_are_rejected(tmp_path, payload):
    path = tmp_path / "prediction.json"
    path.write_text(payload)
    with pytest.raises(PredictionError):
        read_prediction(path)


def test_validation_uses_same_executor_for_baseline_and_candidates(tmp_path):
    program = tmp_path / "candidate.py"
    program.write_text("print('candidate')")

    class FakeExecutor:
        def __init__(self, workspace, *, image):
            assert image == "fixture-image"
            self.workspace = workspace

        def __call__(self, code):
            assert code == "print('candidate')"
            (self.workspace / "working/prediction.json").write_text(
                '{"prediction": 2.5}'
            )
            return ExecutionResult(["ok"], 0.01, None, None, [])

    report, path = evaluate_validation(
        program,
        _dataset(),
        image="fixture-image",
        artifact_root=tmp_path / "artifacts",
        executor_type=FakeExecutor,
    )

    assert report["total_weeks"] == 35
    assert report["successful_weeks"] == 35
    assert report["mae"] == 2.5
    assert json.loads(path.read_text())["mae"] == 2.5


def test_execution_error_invalidates_candidate_mae(tmp_path):
    program = tmp_path / "broken.py"
    program.write_text("raise RuntimeError()")

    class FakeExecutor:
        def __init__(self, workspace, *, image):
            pass

        def __call__(self, code):
            return ExecutionResult(["failure"], 0.01, "RuntimeError", {}, [])

    report, _ = evaluate_validation(
        program,
        _dataset(),
        image="fixture-image",
        artifact_root=tmp_path / "artifacts",
        executor_type=FakeExecutor,
    )
    assert report["error_weeks"] == 35
    assert report["mae"] is None


def test_held_out_resume_preserves_failed_week_and_uses_test_history(tmp_path):
    from nir_stage1.evaluate import evaluate_program

    program = tmp_path / "candidate.py"
    program.write_text("pass")
    dataset = _dataset()
    dataset.location = "US"
    attempts = []

    class Executor:
        def __init__(self, workspace, *, image):
            self.workspace = workspace

        def __call__(self, code):
            task = json.loads((self.workspace / "input/task.json").read_text())
            assert task["target_end_date"].startswith(("2025-", "2026-"))
            assert "truth" not in task
            assert "2025-09-13,4" in (self.workspace / "input/history.csv").read_text()
            attempts.append(task["target_end_date"])
            if len(attempts) == 2:
                return ExecutionResult(
                    ["invalid"], 0.1, "ContainerExecutionError", {"returncode": 1}, []
                )
            if len(attempts) == 4:
                return ExecutionResult(
                    ["unavailable"],
                    0.1,
                    "ContainerExecutionError",
                    {"returncode": 125},
                    [],
                )
            (self.workspace / "working/prediction.json").write_text('{"prediction": 4}')
            return ExecutionResult(["ok"], 0.1, None, None, [])

    options = dict(
        split="test",
        image="test",
        artifact_root=tmp_path / "run",
        checkpoint=True,
        executor_type=Executor,
    )
    with pytest.raises(OSError):
        evaluate_program(program, dataset, **options)
    report, _ = evaluate_program(program, dataset, **options)
    assert report["status"] == "ERROR" and report["mae"] is None
    assert report["successful_weeks"] == 34
    assert len(attempts) == 36 and attempts[3] == attempts[4]
    assert report["folds"][0]["absolute_error"] == 5
    assert evaluate_program(program, dataset, **options)[0] == report
    assert len(attempts) == 36
    program.write_text("print(1)")
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        evaluate_program(program, dataset, **options)


@pytest.mark.docker
def test_synthetic_held_out_docker(tmp_path):
    from nir_stage1.evaluate import evaluate_program

    class OneWeek:
        location = "US"

        def folds(self, split):
            assert split == "test"
            return _dataset().folds(split)[:1]

    report, _ = evaluate_program(
        Path("scripts/stage1/baseline.py"),
        OneWeek(),
        split="test",
        image="nir-stage0-executor:latest",
        artifact_root=tmp_path,
    )
    assert report["folds"][0]["prediction"] == 4
    assert report["mae"] == 5
