"""Export the validation forecast of a Stage 2 node alongside two references."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from nir_stage1.data import ForecastFold
from nir_stage1.evaluate import evaluate_validation
from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import DATA_PATH, ROOT, load_verified_dataset

from .config import validate_tree_id
from .tree import (
    compact_validation,
    read_json,
    sha256_file,
    validate_tree,
)

OUTPUT = ROOT / "artifacts/stage2/forecasts"
EXECUTOR_IMAGE = "nir-stage0-executor:latest"
PREDICTION_COLUMNS = ("baseline", "manual_ridge", "candidate")
REGION_NAMES = {
    "US": "США",
    "06": "Калифорния",
    "36": "Нью-Йорк",
    "48": "Техас",
    "12": "Флорида",
    "17": "Иллинойс",
}


def _aligned_predictions(
    report: dict[str, Any],
    folds: tuple[ForecastFold, ...],
    *,
    code_sha256: str,
    validation: dict[str, Any],
) -> list[float]:
    if (
        not isinstance(report, dict)
        or report.get("split") != "validation"
        or report.get("status") != "PASS"
    ):
        raise ValueError("expected a successful validation report")
    if report.get("program_sha256") != code_sha256:
        raise ValueError("forecast report was produced by different code")

    records = report.get("folds")
    if not isinstance(records, list) or len(records) != len(folds):
        raise ValueError(f"forecast report must cover {len(folds)} validation weeks")
    by_date = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(
            record.get("target_end_date"), str
        ):
            raise ValueError("forecast record must contain a target_end_date")
        target = record["target_end_date"]
        if target in by_date:
            raise ValueError(f"duplicate forecast for {target}")
        by_date[target] = record

    aligned, values = [], []
    for fold in folds:
        target = fold.target_end_date.isoformat()
        record = by_date.get(target)
        if record is None:
            raise ValueError(f"missing forecast for {target}")
        for field in ("issue_date", "reference_date", "as_of"):
            if record.get(field) != getattr(fold, field).isoformat():
                raise ValueError(
                    f"forecast {field} does not match the dataset for {target}"
                )
        value = record.get("prediction")
        if (
            record.get("status") != "PASS"
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"invalid prediction for {target}")
        aligned.append(record)
        values.append(float(value))

    saved_hash = validation.get("prediction_vector_sha256")
    actual_hash = compact_validation({**report, "folds": aligned})[
        "prediction_vector_sha256"
    ]
    if not saved_hash or actual_hash != saved_hash:
        raise ValueError("forecast vector does not match the saved validation checksum")
    mae = _mae(values, [fold.truth for fold in folds])
    if not math.isclose(mae, validation["mae"], rel_tol=0, abs_tol=1e-8):
        raise ValueError("forecast MAE does not match the saved validation score")
    return values


def _candidate_forecast(
    tree_dir, node_id, dataset, folds, *, evaluator, report_dir=None
):
    program = tree_dir / "nodes" / node_id / "candidate.py"
    validation = read_json(program.with_name("validation.json"))
    code_sha256 = sha256_file(program)
    reports = sorted(((report_dir or tree_dir) / "raw" / node_id).glob("*/report.json"))

    if reports:
        for path in reports:
            try:
                predictions = _aligned_predictions(
                    read_json(path),
                    folds,
                    code_sha256=code_sha256,
                    validation=validation,
                )
            except ValueError as exc:
                report_error = exc
                continue
            return predictions, "saved report"
        raise ValueError(
            f"{node_id}: no matching saved forecast report ({report_error})"
        )

    with TemporaryDirectory(prefix="nir-forecast-") as directory:
        report, _ = evaluator(
            program, dataset, image=EXECUTOR_IMAGE, artifact_root=Path(directory)
        )
        predictions = _aligned_predictions(
            report, folds, code_sha256=code_sha256, validation=validation
        )
    return predictions, "Docker validation"


def _mae(predictions, truth) -> float:
    return math.fsum(
        abs(prediction - observed)
        for prediction, observed in zip(predictions, truth, strict=True)
    ) / len(truth)


def _write_csv(path: Path, folds, truth, predictions) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("issue_date", "target_end_date", "truth", *PREDICTION_COLUMNS))
        writer.writerows(
            (
                fold.issue_date,
                fold.target_end_date,
                observed,
                baseline,
                ridge,
                candidate,
            )
            for fold, observed, baseline, ridge, candidate in zip(
                folds,
                truth,
                *(predictions[name] for name in PREDICTION_COLUMNS),
                strict=True,
            )
        )


def _write_chart(
    output: Path, tree_id, node_id, dates, truth, predictions, maes, location
) -> None:
    from matplotlib import dates as mdates
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    figure = Figure(figsize=(11, 5.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(dates, truth, color="#1B2230", linewidth=2.4, label="Факт")
    for key, label, color, line, width in (
        ("baseline", "Baseline", "#64748B", "--", 1.8),
        ("manual_ridge", "Ручная Ridge", "#2563A6", "-.", 1.9),
        ("candidate", f"Узел {node_id}", "#BB3E1D", "-", 2.2),
    ):
        mae = f"{maes[key]:,.2f}".replace(",", " ").replace(".", ",")
        axes.plot(
            dates,
            predictions[key],
            color=color,
            linestyle=line,
            linewidth=width,
            label=f"{label} · MAE {mae}",
        )

    figure.suptitle(
        f"Недельные госпитализации с гриппом · {REGION_NAMES[location]}",
        fontsize=17,
        fontweight="bold",
    )
    period = f"{dates[0]:%d.%m.%Y} – {dates[-1]:%d.%m.%Y}"
    axes.set_title(f"Validation · {tree_id} · {node_id} · {period}", fontsize=10)
    axes.set(xlabel="Дата целевой недели", ylabel="Госпитализации", ylim=(0, None))
    axes.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=15))
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    axes.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " "))
    )
    axes.grid(axis="y", color="#E2E8F0")
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper left", frameon=False, ncol=2)
    figure.savefig(output / "forecast.png", dpi=180)
    figure.savefig(output / "forecast.svg")


def plot_forecasts(
    tree_dir: Path,
    node_id: str,
    *,
    output_dir: Path | None = None,
    evaluator=evaluate_validation,
) -> tuple[Path, dict[str, float], str]:
    tree_dir = tree_dir.resolve()
    tree = validate_tree(tree_dir)
    tree_id = validate_tree_id(tree["tree_id"])
    location = tree["task"].get("location", "US")
    data_path = (
        DATA_PATH if location == "US" else DATA_PATH.parent / location / DATA_PATH.name
    )
    if tree["task"].get("dataset_sha256") != sha256_file(data_path):
        raise ValueError("tree and local validation dataset have different checksums")
    if node_id == tree["root_id"]:
        raise ValueError(
            "choose a generated candidate; the root is already plotted as baseline"
        )
    node = next((node for node in tree["nodes"] if node["node_id"] == node_id), None)
    if node is None or node["status"] != "PASS":
        raise ValueError(f"{node_id}: expected an existing successful candidate")

    output = (output_dir or OUTPUT / tree_id / node_id).resolve()
    if output.is_relative_to(tree_dir):
        raise ValueError("write forecast artifacts outside the input tree")

    dataset = load_verified_dataset(data_path)
    folds = dataset.folds("validation")
    truth = [fold.truth for fold in folds]
    candidate, source = _candidate_forecast(
        tree_dir, node_id, dataset, folds, evaluator=evaluator
    )
    predictions = {
        "baseline": [fold.history[-1][1] for fold in folds],
        "manual_ridge": [forecast_manual_ridge(fold) for fold in folds],
        "candidate": candidate,
    }
    maes = {key: _mae(values, truth) for key, values in predictions.items()}

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".forecast-", dir=output) as directory:
        staging = Path(directory)
        dates = [fold.target_end_date for fold in folds]
        _write_chart(
            staging, tree_id, node_id, dates, truth, predictions, maes, location
        )
        _write_csv(staging / "forecast.csv", folds, truth, predictions)
        for path in staging.iterdir():
            path.replace(output / path.name)
    return output, maes, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--node", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        output, maes, source = plot_forecasts(
            args.tree, args.node, output_dir=args.output_dir
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Forecast plot failed: {exc}\n")

    print(f"Forecast files: {output} ({source})")
    print(
        "Validation MAE "
        + ", ".join(f"{key}={value:.2f}" for key, value in maes.items())
    )


if __name__ == "__main__":
    main()
