"""
Additive Seasonal Offset forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days (exactly 52 weeks, same day-of-week).
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_target.
  3. Compute recent_last_year = last_observed_date - 364 days.
     Find its admissions (exact match or closest within ±7 days). Call this seasonal_recent.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is found AND seasonal_target is found:
       forecast = last_observed_value + (seasonal_target - seasonal_recent)
  6. Else if seasonal_target is found: forecast = seasonal_target (seasonal naive fallback).
  7. Else: forecast = last_observed_value.
  8. If history empty, forecast = 0.
  9. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (seasonal naive, MAE 470.77) always uses the value from the same
  calendar week last year. The additive seasonal offset extends this: when the
  gap between the last observation and the target is small (≤42 days), we add
  the absolute seasonal change observed last year (seasonal_target - seasonal_recent)
  to the last observed value. This captures the seasonal shape additively, which
  is more stable than a multiplicative ratio when values are small (near-zero in
  off-season) and avoids explosive scaling. When the current season's overall
  level differs from last year, this adjustment provides a better estimate than
  simply copying last year's target-date value.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27
  target_lag_days = (2024-11-16 - 2024-04-27).days = 203
  Since 203 > 42, fallback branch is taken.
  target_last_year = 2024-11-16 - 364 days = 2023-11-18
  seasonal_target = 373 (exact match in history)
  Forecast = 373.0
"""

import json
import math
import os

import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value for target_date (exact match or closest within ±max_days).

    Returns None if no row is within the tolerance.
    """
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within ±max_days
    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        # Step 2: Compute target_last_year = target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest_value(df, target_last_year)

        # Step 3: Compute recent_last_year = last_observed_date - 364 days
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_closest_value(df, recent_last_year)

        # Step 4: Compute target_lag_days
        target_lag_days = (target_end_date - last_observed_date).days

        # Steps 5-7: Main logic
        if (
            target_lag_days <= 42
            and seasonal_recent is not None
            and seasonal_target is not None
        ):
            # Additive seasonal offset: adjust last observed by last year's seasonal change
            prediction = last_observed_value + (seasonal_target - seasonal_recent)
        elif seasonal_target is not None:
            # Seasonal naive fallback
            prediction = seasonal_target
        else:
            # Last resort: use last observed value
            prediction = last_observed_value

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
