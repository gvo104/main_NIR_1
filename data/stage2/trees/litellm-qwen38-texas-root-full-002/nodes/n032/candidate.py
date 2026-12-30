"""
Distance-weighted seasonal reference forecast for weekly Texas influenza hospital admissions.

Mechanism: Compute the prior-year target date (target_end_date - 365 days).
Find all observations whose date falls within ±14 days of this prior-year target.
For each observation in the neighborhood, compute an exponential proximity weight:
    weight = exp(-distance_days / 7.0)
where distance_days is the absolute difference in days between the observation
date and the prior-year target date. The forecast is the weighted average of
admissions using these weights.

This improves over a flat median by giving more importance to observations
closer to the target date, which is beneficial when the seasonal curve is steep
(rising or falling) within the ±14-day window.

Fallback: If no observations fall within ±14 days of the prior-year target,
use the median of the last min(12, n) observations.

Applicability: Works for all forecast origins (both short-lag and long-lag).
The seasonal naive approach leverages the recurring annual pattern in influenza
hospitalizations, which is more reliable than trend extrapolation for this domain.

Deviation from parent: Replaces the flat median of neighborhood observations
with an exponential distance-weighted average, so that observations closer to
the prior-year target date contribute more to the forecast.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Compute prior-year target date
        prior_year_target = target_end_date - pd.Timedelta(days=365)

        # Find all observations within ±14 days of prior_year_target
        date_diffs = (df["date"] - prior_year_target).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        W = df[mask].copy()

        if len(W) >= 1:
            # Main mechanism: exponential distance-weighted average
            # Compute distance in days for each observation in the window
            distances = (
                W["date"] - prior_year_target
            ).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)

            # Weighted average
            total_weight = weights.sum()
            if total_weight > 0:
                prediction = float(
                    np.dot(weights, W["admissions"].values) / total_weight
                )
            else:
                prediction = float(W["admissions"].median())
        else:
            # Fallback: median of last min(12, n) observations
            k = min(12, n)
            prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
