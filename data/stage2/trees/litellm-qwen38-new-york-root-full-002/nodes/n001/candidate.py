"""
Annual Analogue (Same Calendar Week Last Year) forecaster for weekly NY influenza admissions.

Mechanism: The value at the same calendar week in the previous year (target_end_date - 364 days,
preserving Saturday alignment) captures seasonal timing and magnitude. This is the primary signal
for long-lag origins where recent data is stale, and a strong baseline for short-lag origins.

Fallback hierarchy:
1. Closest observation within ±14 days of (target_end_date - 364d)
2. Closest observation within ±28 days of (target_end_date - 364d)
3. Median of observations in the same calendar month of the previous year
4. Median of observations in the same calendar month (any year)
5. Median of all available observations
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute the same-week-last-year date (364 days = 52 weeks, preserves weekday)
    target_minus_1yr = target_end_date - pd.Timedelta(days=364)

    # Compute absolute date differences
    date_diff = (df["date"] - target_minus_1yr).abs()

    forecast = None

    # Step 1: closest within ±14 days
    mask_14 = date_diff <= pd.Timedelta(days=14)
    if mask_14.any():
        candidates = df[mask_14].copy()
        candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
        closest = candidates.loc[candidates["diff"].idxmin()]
        forecast = float(closest["admissions"])

    # Step 2: closest within ±28 days
    if forecast is None:
        mask_28 = date_diff <= pd.Timedelta(days=28)
        if mask_28.any():
            candidates = df[mask_28].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            forecast = float(closest["admissions"])

    # Step 3: median of same calendar month in the previous year
    if forecast is None:
        target_month = target_end_date.month
        prev_year = target_end_date.year - 1
        mask_month_prev = (df["date"].dt.month == target_month) & (
            df["date"].dt.year == prev_year
        )
        if mask_month_prev.any():
            forecast = float(df.loc[mask_month_prev, "admissions"].median())

    # Step 4: median of same calendar month (any year)
    if forecast is None:
        mask_month = df["date"].dt.month == target_month
        if mask_month.any():
            forecast = float(df.loc[mask_month, "admissions"].median())

    # Step 5: median of all observations
    if forecast is None:
        forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
