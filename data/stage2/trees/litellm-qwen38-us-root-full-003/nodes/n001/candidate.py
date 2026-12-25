"""
Annual Analogue forecaster for weekly US influenza hospital admissions.

Mechanism: The influenza season repeats annually with similar timing and magnitude.
The value at the same calendar week in the prior year (target_end_date - 364 days)
is used as the point forecast. 364 days = exactly 52 weeks, preserving day-of-week
alignment (all dates are Saturdays).

Fallback: If history has fewer than 53 rows (cannot reach one year back), use
the closest observation to the same ISO week-of-year in any available year.

Deterministic, no fitting required.
"""

import json
import os
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Compute anchor: exactly one year (52 weeks) before target
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find the observation closest to the anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        forecast = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        # Find same ISO week in a different year
        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            # Use the most recent observation with that week
            candidates = candidates.sort_values("date", ascending=False)
            forecast = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            forecast = float(df.loc[closest_idx, "admissions"])

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
