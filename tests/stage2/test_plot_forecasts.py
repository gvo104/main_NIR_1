import csv
import math
from pathlib import Path
from xml.etree import ElementTree

import pytest

from nir_stage2.pipeline import build_tree
from nir_stage2.plot_forecasts import plot_forecasts
from nir_stage2.tree import atomic_write_json, freeze_tree, read_json, sha256_file
from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import DATA_PATH, load_verified_dataset

from test_planning import Client, config


def _evaluator(program, dataset, *, image, artifact_root):
    factor = 1.0 if program.parent.name == "n000" else 0.75
    records = [
        {
            "target_end_date": fold.target_end_date.isoformat(),
            "issue_date": fold.issue_date.isoformat(),
            "reference_date": fold.reference_date.isoformat(),
            "as_of": fold.as_of.isoformat(),
            "status": "PASS",
            "prediction": fold.history[-1][1] * factor,
            "absolute_error": abs(fold.history[-1][1] * factor - fold.truth),
        }
        for fold in dataset.folds("validation")
    ]
    report = {
        "program_sha256": sha256_file(program),
        "status": "PASS",
        "split": "validation",
        "total_weeks": len(records),
        "successful_weeks": len(records),
        "error_weeks": 0,
        "mae": math.fsum(record["absolute_error"] for record in records) / len(records),
        "folds": records,
    }
    path = artifact_root / "fake" / "report.json"
    atomic_write_json(path, report)
    return report, path


@pytest.fixture
def tree_dir(tmp_path):
    _, directory = build_tree(
        config(tmp_path),
        tree_id="plot-forecast",
        artifact_root=tmp_path / "runs",
        client=Client(),
        evaluator=_evaluator,
        progress=lambda _: None,
    )
    return directory


def test_exports_aligned_scores_without_executor(tree_dir, tmp_path):
    path = next((tree_dir / "raw/n001").glob("*/report.json"))
    report = read_json(path)
    report["folds"].reverse()
    atomic_write_json(path, report)

    def unexpected_execution(*args, **kwargs):
        pytest.fail("the matching report should be reused")

    output, maes, source = plot_forecasts(
        tree_dir, "n001", output_dir=tmp_path / "output", evaluator=unexpected_execution
    )
    assert source == "saved report"
    with (output / "forecast.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    dates = [row["target_end_date"] for row in rows]
    assert len(dates) == 35
    assert dates == sorted(record["target_end_date"] for record in report["folds"])
    for column, score in maes.items():
        assert score == pytest.approx(
            math.fsum(abs(float(row[column]) - int(row["truth"])) for row in rows) / 35
        )
    assert maes["baseline"] == pytest.approx(6332.714285714285)
    assert maes["manual_ridge"] == pytest.approx(4780.17, abs=0.005)
    assert maes["candidate"] == report["mae"]
    assert (output / "forecast.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    svg = ElementTree.parse(output / "forecast.svg").getroot()
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda report: report["folds"].pop(), "35 validation weeks"),
        (
            lambda report: report["folds"][0].update(target_end_date="2000-01-01"),
            "missing forecast",
        ),
        (lambda report: report["folds"][0].update(prediction=1.0), "checksum"),
        (lambda report: report.update(program_sha256="wrong"), "different code"),
    ],
)
def test_rejects_mismatched_saved_forecasts(tree_dir, tmp_path, change, error):
    path = next((tree_dir / "raw/n001").glob("*/report.json"))
    report = read_json(path)
    change(report)
    atomic_write_json(path, report)

    output = tmp_path / "output"
    with pytest.raises(ValueError, match=error):
        plot_forecasts(tree_dir, "n001", output_dir=output)
    assert not output.exists()


def test_reconstructs_frozen_forecasts_using_evaluator(tree_dir, tmp_path):
    frozen = freeze_tree(tree_dir, destination_root=tmp_path / "frozen")
    paths = []

    def evaluator(program, dataset, **kwargs):
        paths.append(kwargs["artifact_root"])
        assert not kwargs["artifact_root"].is_relative_to(frozen)
        assert program == frozen / "nodes/n001/candidate.py"
        return _evaluator(program, dataset, **kwargs)

    _, maes, source = plot_forecasts(
        frozen, "n001", output_dir=tmp_path / "output", evaluator=evaluator
    )
    assert source == "Docker validation"
    assert len(paths) == 1
    assert not paths[0].exists()
    assert maes["candidate"] == read_json(frozen / "nodes/n001/validation.json")["mae"]


def test_rejects_missing_candidate_and_output_inside_tree(tree_dir: Path):
    with pytest.raises(ValueError, match="existing successful candidate"):
        plot_forecasts(tree_dir, "n999")
    with pytest.raises(ValueError, match="outside the input tree"):
        plot_forecasts(tree_dir, "n001", output_dir=tree_dir / "forecast")


@pytest.mark.parametrize(
    ("location", "baseline_mae", "ridge_mae"),
    [("06", 525.77, 482.04), ("36", 370.46, 264.34)],
)
def test_regional_ridge_uses_verified_validation_data(
    location, baseline_mae, ridge_mae
):
    path = DATA_PATH.parent / location / DATA_PATH.name
    dataset = load_verified_dataset(path)
    assert dataset.location == location
    folds = dataset.folds("validation")
    assert len(folds) == 35
    predictions = [forecast_manual_ridge(fold) for fold in folds]
    assert all(math.isfinite(value) and value >= 0 for value in predictions)
    baseline_error = math.fsum(
        abs(fold.history[-1][1] - fold.truth) for fold in folds
    ) / len(folds)
    ridge_error = math.fsum(
        abs(value - fold.truth) for value, fold in zip(predictions, folds, strict=True)
    ) / len(folds)
    assert baseline_error == pytest.approx(baseline_mae, abs=0.005)
    assert ridge_error == pytest.approx(ridge_mae, abs=0.005)
