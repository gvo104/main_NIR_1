"""
Multiplicative Seasonal Ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. Compute target_last_year = target_end_date - 364 days. Find its admissions
     (exact match or closest within ±7 days). Call this seasonal_target.
  3. Compute recent_last_year = last_observed_date - 364 days. Find its admissions
     (exact match or closest within ±7 days). Call this seasonal_recent.
  4. Compute target_lag_days = (target_end_date - last_observed_date).days.
  5. If target_lag_days <= 42 AND seasonal_recent is found and > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)
  6. Else: forecast = seasonal_target (seasonal naive fallback).
  7. If seasonal_target not found, fall back to last_observed_value.
  8. If history empty, forecast = 0.
  9. Clamp to max(0, forecast), ensure finite.

Rationale:
  The parent (seasonal naive, MAE 470.77) uses only last year's same-week value,
  ignoring that this year's overall level may differ. The multiplicative ratio
  scales the recent observation by the year-over-year seasonal shape ratio
  (target_last_year / recent_last_year), capturing both the current season's
  intensity and the expected seasonal progression. For short-lag origins (<=42 days),
  this should reduce bias when this year's flu intensity differs from last year's.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_observed_value = 182
  target_lag_days = 14
  target_last_year = 2024-11-23 - 364 = 2023-11-25, seasonal_target = 534
  recent_last_year = 2024-11-09 - 364 = 2023-11-11, seasonal_recent = 427
  Since 14 <= 42 and 427 > 0:
    forecast = 182 * (534/427) ≈ 227.6
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    # Exact match
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Closest within max_days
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
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        else:
            # Find seasonal_recent (last year's value at recent week)
            recent_last_year = last_observed_date - pd.Timedelta(days=364)
            seasonal_recent = find_admissions_near_date(df, recent_last_year)

            if (
                target_lag_days <= 42
                and seasonal_recent is not None
                and seasonal_recent > 0
            ):
                # Multiplicative seasonal ratio
                prediction = last_observed_value * (seasonal_target / seasonal_recent)
            else:
                # Seasonal naive fallback
                prediction = seasonal_target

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
