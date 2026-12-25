"""
Annual Analogue (same week last year) forecasting for NY influenza hospital admissions.

Mechanism: Compute ref_date = target_end_date - 364 days. Find the row in history
whose date is closest to ref_date within ±14 days. Forecast = that row's admissions.
Fallback: if no row within ±14 days, use median of all rows in the same calendar
month as ref_date; if still unavailable, use overall median of history. Clip to 0.

Applicability: Most accurate when no recent in-season data exists (long lag) and
a reasonable baseline in short lag. The 364-day offset (52 weeks) preserves the
day-of-week alignment for weekly Saturday-dated observations.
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

    # Compute reference date (same week last year, 364 days = 52 weeks)
    ref_date = target_end_date - pd.Timedelta(days=364)

    # Find closest date within ±14 days of ref_date
    date_diffs = (df["date"] - ref_date).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        # Pick the closest match
        idx = date_diffs[mask].idxmin()
        forecast = float(df.loc[idx, "admissions"])
    else:
        # Fallback 1: median of rows in the same calendar month and year as ref_date
        ref_month = ref_date.month
        ref_year = ref_date.year
        month_mask = (df["date"].dt.month == ref_month) & (
            df["date"].dt.year == ref_year
        )
        if month_mask.any():
            forecast = float(df.loc[month_mask, "admissions"].median())
        else:
            # Fallback 2: overall median of history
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
