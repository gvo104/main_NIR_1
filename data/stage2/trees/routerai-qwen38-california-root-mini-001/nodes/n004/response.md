```python
#!/usr/bin/env python3
"""
Short-lag persistence branch for weekly California influenza hospital admissions.

Mechanism: When the latest released observation is within 21 days of target_end_date,
the current level (latest value) is a stronger short-horizon signal than the previous-year
same week. For longer gaps (> 21 days), we fall back to the 52-week analogue approach.

This addresses the parent's weakness: when recent data is available (lag <= 21 days),
the 52-week analogue can be in a different seasonal phase and produce poor forecasts.
For example, at target_end_date=2024-11-23, the latest observation (2024-11-09, value=142)
is much more informative than the 52-week analogue (2023-11-25, value=459).

Fallback chain for long-lag (>21 days):
1. Closest observation within ±7 days of analogue_date (target_end_date - 364d)
2. Median of observations in the same calendar month of the prior year
3. Overall median of all history

No randomness; deterministic.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Replace NaN admissions with 0, clip to 0
    df["admissions"] = df["admissions"].fillna(0).clip(lower=0)

    # Step 2: If no rows remain, write prediction = 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 3: Compute lag_days
    latest_date = df["date"].max()
    lag_days = (target_end_date - latest_date).days

    # Step 4: Short-lag branch
    if lag_days <= 21:
        forecast = float(df.loc[df["date"] == latest_date, "admissions"].iloc[-1])
    else:
        # Step 5: Long-lag branch - 52-week analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        closest_idx = date_diffs.idxmin()
        closest_diff_days = date_diffs[closest_idx].days

        if closest_diff_days <= 7:
            forecast = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of same calendar month in prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1
            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            month_rows = df[month_mask]
            if len(month_rows) > 0:
                forecast = float(month_rows["admissions"].median())
            else:
                forecast = float(df["admissions"].median())

    # Step 6: Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = float(df["admissions"].median())
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```