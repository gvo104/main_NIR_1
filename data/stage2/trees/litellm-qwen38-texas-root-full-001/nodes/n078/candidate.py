"""
Multiplicative Seasonal Ratio for weekly Texas influenza hospital admissions forecast.

Mechanism:
  1. Read task.json to get target_end_date. Read history.csv, sort by date.
  2. If history is empty, write prediction 0.
  3. Compute last_observed_date and last_observed_value from the final row.
  4. Compute target_last_year = target_end_date - 364 days. Search history for a row
     with date within ±7 days of target_last_year; take its admissions as seasonal_target.
  5. Compute recent_last_year = last_observed_date - 364 days. Search history for a row
     with date within ±7 days of recent_last_year; take its admissions as seasonal_recent.
  6. If seasonal_target is not None AND seasonal_recent is not None AND seasonal_recent > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_observed_value.
  9. Clamp forecast to max(0, forecast). Ensure finite. Write to ./working/prediction.json.

Rationale (deviation from parent):
  The parent uses an additive offset: seasonal_target + (last_observed_value - seasonal_recent).
  This direction replaces it with a multiplicative ratio: last_observed_value * (seasonal_target / seasonal_recent).
  The multiplicative form captures both the seasonal shape and the year-to-year intensity shift
  proportionally. Ancestor n018 (multiplicative ratio) scored MAE 343.01, substantially better
  than the parent n038 (additive) at MAE 403.26. The additive form amplifies single-week noise
  through subtraction when seasonal_recent is moderate, while the multiplicative form preserves
  the proportional seasonal structure.

Control input trace:
  target_end_date = 2024-11-23
  last_observed_date = 2024-11-09, last_observed_value = 182
  target_lag_days = 14
  target_last_year = 2023-11-25, seasonal_target = 534
  recent_last_year = 2023-11-11, seasonal_recent = 427
  Since 534 is not None AND 427 is not None AND 427 > 0:
    forecast = 182 * (534 / 427) ≈ 227.61
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        seasonal_recent = find_admissions_near_date(df, recent_last_year)

        if (
            seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif seasonal_target is not None:
            prediction = seasonal_target
        else:
            prediction = last_observed_value

    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
