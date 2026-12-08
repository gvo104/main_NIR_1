#!/usr/bin/env python3
"""
Weighted multi-point annual analogue for long-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Persistence - use the last observed value.
  Rationale: When the target is close to the last observation, the most recent value
  is the best predictor.

- Long-lag regime (target_lag_days > 14): Weighted multi-point annual analogue.
  Compute anchor = target_end_date - 364 days. Find all rows in history within 21 days
  of anchor. If more than 3 exist, take the 3 closest. Compute inverse-distance weights
  w_i = 1.0 / (1.0 + |date_diff_i|.days), normalize to sum to 1, and predict the
  weighted average of their admissions.

  Rationale: A single annual analogue point is sensitive to one noisy week. Averaging
  the 3 closest observations to the anchor with inverse-distance weights reduces
  variance while preserving the seasonal signal. Expected small MAE reduction on the
  long-lag origins where a single off-week could shift the forecast by hundreds of
  admissions.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- No rows within 21 days of anchor: median of all observations
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: weighted multi-point annual analogue
            anchor = target_end_date - pd.Timedelta(days=364)

            # Find all rows within 21 days of anchor
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=21)
            candidates = df[mask].copy()
            candidates["abs_diff_days"] = date_diffs[mask].dt.days

            if len(candidates) == 0:
                # Fallback: median of all observations
                prediction = float(df["admissions"].median())
            else:
                # Take up to 3 closest
                if len(candidates) > 3:
                    candidates = candidates.nsmallest(3, "abs_diff_days")

                # Compute inverse-distance weights
                weights = 1.0 / (1.0 + candidates["abs_diff_days"].values.astype(float))
                weights = weights / weights.sum()

                # Weighted average
                prediction = float(
                    np.dot(weights, candidates["admissions"].values.astype(float))
                )

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
