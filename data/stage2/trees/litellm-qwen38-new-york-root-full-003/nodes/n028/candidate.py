"""
Ratio-scaled seasonal reference for short-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  1. Compute ref_target = target_end_date - 364 days. Find the row in history closest to ref_target within ±14 days; call its value seasonal_ref.
  2. Compute ref_recent = last_observed_date - 364 days. Find the row closest to ref_recent within ±14 days; call its value last_year_recent.
  3. If both found and last_year_recent > 0: ratio = last_value / last_year_recent. If 0.1 <= ratio <= 3.0: forecast = seasonal_ref * ratio. Else: forecast = last_value (persistence fallback).
  4. If either reference not found: forecast = last_value (persistence fallback).
- For long-lag origins (lag_days > 28): single-year seasonal reference with median fallback (same as parent).

Applicability: During the rising or falling phase of the influenza season, pure persistence underestimates or overestimates the next week. Scaling the same-week-last-year value by the ratio of the current recent observation to last year's value at the same calendar point captures year-to-year intensity while preserving seasonal shape.

Deviation from parent: The parent uses pure persistence for short-lag origins. This implementation adds a ratio-scaled seasonal reference that captures the seasonal trajectory while adjusting for year-to-year intensity differences.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the row in df closest to target_date within tolerance_days. Returns the admissions value or None."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_observed_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])

    # Compute lag in days
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 28:
        # Short lag: ratio-scaled seasonal reference
        # Step 1: Find seasonal_ref (same week last year as target)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_ref = find_closest(df, ref_target, tolerance_days=14)

        # Step 2: Find last_year_recent (same week last year as last observation)
        ref_recent = last_observed_date - pd.Timedelta(days=364)
        last_year_recent = find_closest(df, ref_recent, tolerance_days=14)

        # Step 3 & 4: Apply ratio scaling or fallback
        if (
            seasonal_ref is not None
            and last_year_recent is not None
            and last_year_recent > 0
        ):
            ratio = last_value / last_year_recent
            if 0.1 <= ratio <= 3.0:
                forecast = seasonal_ref * ratio
            else:
                forecast = last_value  # persistence fallback
        else:
            forecast = last_value  # persistence fallback
    else:
        # Long lag: single-year seasonal reference (k=1)
        ref = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback: overall median
            forecast = float(df["admissions"].median())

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
