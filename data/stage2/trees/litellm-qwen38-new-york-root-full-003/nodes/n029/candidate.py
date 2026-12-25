"""
Weighted multi-week seasonal reference for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28):
  1. Compute ref = target_end_date - 364 days (same calendar week last year).
  2. Select all rows in history with |date - ref| <= 21 days.
  3. If no rows found: forecast = median of all admissions (fallback).
  4. If exactly one row: forecast = that row's admissions (matches parent behavior).
  5. If multiple rows: compute weights w_i = exp(-|date_i - ref| / 7) for each row.
     forecast = sum(w_i * admissions_i) / sum(w_i).

Applicability: For long-lag origins where the most recent observation is far from
the target date, the same-calendar-week value from the most recent year is the
best available proxy. Averaging all available weeks within a ±21-day window of
the reference date, weighted by exponential decay of distance, reduces variance
from week-to-week random fluctuation while staying within the same season.
When only one week is available (as in the control case), the result equals
the parent's single-point lookup, confirming the fallback is safe.

Deviation from parent: The parent selects only the single closest row within
±14 days. This direction expands the window to ±21 days and uses exponential
decay weighting when multiple qualifying rows exist, reducing variance without
introducing bias from distant weeks.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: persistence (last row's admissions)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: weighted multi-week seasonal reference
        ref = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±21 days of ref
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=21)
        selected = df[mask]

        if len(selected) == 0:
            # Fallback: overall median
            forecast = float(df["admissions"].median())
        elif len(selected) == 1:
            # Single row: use its value directly (matches parent behavior)
            forecast = float(selected["admissions"].iloc[0])
        else:
            # Multiple rows: exponential decay weighted average
            distances = (selected["date"] - ref).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-distances / 7.0)
            forecast = float(
                np.sum(weights * selected["admissions"].values) / np.sum(weights)
            )

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
