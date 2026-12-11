#!/usr/bin/env python3
"""
Annual Analogue (52-Week Calendar Match) for weekly California influenza hospital admissions.

Mechanism: The value 364 days (exactly 52 weeks) before target_end_date captures the
seasonal position. Since 364 days preserves day-of-week, the Saturday alignment is
automatic. This is most informative for long-lag scenarios where recent observations
are in a different season than the target.

Fallback chain:
1. Closest observation within ±7 days of analogue_date → use its value.
2. Median of observations in the same calendar month of the prior year.
3. Overall median of all history.

No future data is used: analogue_date = target_end_date - 364d is always well before
issue_date given the small gap between issue_date and target_end_date.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 2: Compute analogue_date (exactly 52 weeks prior)
    analogue_date = target_end_date - pd.Timedelta(days=364)

    # Step 3: Find closest row to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    closest_idx = date_diffs.idxmin()
    closest_diff_days = date_diffs[closest_idx].days

    if closest_diff_days <= 7:
        # Main mechanism: use the closest observation
        forecast = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback 1: median of same calendar month in the prior year
        target_month = target_end_date.month
        prior_year = target_end_date.year - 1

        month_mask = (df["date"].dt.month == target_month) & (
            df["date"].dt.year == prior_year
        )
        month_rows = df[month_mask]

        if len(month_rows) > 0:
            forecast = float(month_rows["admissions"].median())
        else:
            # Fallback 2: overall median of all history
            forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = float(df["admissions"].median())
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
