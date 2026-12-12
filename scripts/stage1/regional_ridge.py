"""Export validation persistence and manual Ridge forecasts for two regions."""

import argparse
import csv
import math
from pathlib import Path

from nir_stage1.manual_ridge import forecast_manual_ridge
from nir_stage1.prepare import DATA_PATH, load_verified_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fields = (
        "location",
        "issue_date",
        "target_end_date",
        "truth",
        "baseline",
        "manual_ridge",
    )
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for location in ("06", "36"):
            data_path = DATA_PATH.parent / location / DATA_PATH.name
            dataset = load_verified_dataset(data_path)
            if dataset.location != location:
                raise ValueError(f"incorrect dataset location for {location}")
            folds = dataset.folds("validation")
            predictions = [forecast_manual_ridge(fold) for fold in folds]
            if any(not math.isfinite(value) or value < 0 for value in predictions):
                raise ValueError(f"invalid Ridge prediction for {location}")
            for fold, prediction in zip(folds, predictions, strict=True):
                writer.writerow(
                    {
                        "location": location,
                        "issue_date": fold.issue_date.isoformat(),
                        "target_end_date": fold.target_end_date.isoformat(),
                        "truth": fold.truth,
                        "baseline": fold.history[-1][1],
                        "manual_ridge": prediction,
                    }
                )


if __name__ == "__main__":
    main()
