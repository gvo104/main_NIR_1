"""Known-answer checks for the recurring defects in the Stage 2 prompt replay."""

from datetime import date, timedelta
from math import cos, isclose, pi
from pathlib import Path
from tempfile import TemporaryDirectory

from nir_stage0.docker_executor import DockerExecutor
from nir_stage1.evaluate import PredictionError, read_prediction

from .tree import atomic_write_json

TREND_CASE = "n002"
CHECK_CASES = {"n017", "n048", TREND_CASE}


def _fixture(node_id):
    target = date(2024, 10, 5)
    if node_id == "n048":
        return target, [(364, 100), (28, 200)], 500 / 3, 0.01
    if node_id == TREND_CASE:
        # Calendar offsets of 126, 63 and 14 days. Least squares in
        # calendar time followed by a two-week extrapolation gives 190.93.
        return target, [(126, 100), (63, 100), (14, 200)], 190.93264248704668, 0.01
    if node_id == "n017":
        # Three full annual cycles, with the last point near a trough
        # and a peak 26 weeks later. Persistence is approximately 60.
        weekly = [
            (7 * weeks, round(100 + 40 * cos(2 * pi * weeks / 52)))
            for weeks in range(181, 25, -1)
        ]
        return target, weekly, 140.0, 15.0
    raise ValueError(f"unknown prompt check: {node_id}")


def check_candidate(node_id, code, *, image, executor_type=DockerExecutor):
    target, observations, expected, tolerance = _fixture(node_id)
    result = {"expected": expected, "tolerance": tolerance}
    with TemporaryDirectory(prefix="stage2-prompt-check-") as directory:
        workspace = Path(directory)
        inputs = workspace / "input"
        inputs.mkdir()
        (inputs / "history.csv").write_text(
            "date,admissions\n"
            + "".join(
                f"{target - timedelta(days=lag)},{value}\n"
                for lag, value in observations
            ),
            encoding="utf-8",
        )
        atomic_write_json(
            inputs / "task.json",
            {
                "issue_date": (target - timedelta(days=10)).isoformat(),
                "reference_date": (target - timedelta(days=7)).isoformat(),
                "target_end_date": target.isoformat(),
            },
        )
        execution = executor_type(workspace, image=image)(code)
        if execution.exc_type:
            return {**result, "status": "FAIL", "error": execution.exc_type}
        try:
            prediction = read_prediction(workspace / "working/prediction.json")
        except PredictionError as exc:
            return {**result, "status": "FAIL", "error": str(exc)}
    return {
        **result,
        "prediction": prediction,
        "status": (
            "PASS"
            if isclose(prediction, expected, rel_tol=0, abs_tol=tolerance)
            else "FAIL"
        ),
    }
