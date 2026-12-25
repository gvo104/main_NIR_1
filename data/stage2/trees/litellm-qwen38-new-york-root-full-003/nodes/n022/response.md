

```python
"""
Seasonal momentum for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  a) Compute ref_target = target_end_date - 364 days; find the history row
     closest to ref_target within ±14 days → seasonal_target.
  b) Compute ref_last = last_obs_date - 364 days; find the history row
     closest to ref_last within ±14 days → seasonal_last.
  c) If both found and seasonal_last > 0: growth = seasonal_target / seasonal_last;
     forecast = last_value * growth.
  d) Fallback: if either seasonal reference is missing or seasonal_last == 0,
     use persistence (last_value).
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent).
  ref_date = target_end_date - 364 days; closest row within ±14 days;
  fallback to month median, then overall median.

Rationale: In the short-lag case, influenza admissions often show seasonal
acceleration. Pure persistence underestimates the target when the season is
ramping. Scaling by last year's week-over-week growth at the same point in
the season captures this momentum. Example: last value 55, last year same
point 88→178, growth ≈ 2.02, forecast ≈ 111 (between persistence 55 and
seasonal target 178).

Applicability: 28 of 35 validation origins have a 14-day lag (short-lag
branch). The seasonal momentum correction is expected to improve MAE on
these origins where admissions are ramping and the raw last value
underestimates the target.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the admissions value of the row in df closest to target_date
    within tolerance_days. Returns None if no row is within tolerance."""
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

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: seasonal momentum
        last_value = float(df["admissions"].iloc[-1])

        # Find seasonal reference at target week (last year)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest(df, ref_target, tolerance_days=14)

        # Find seasonal reference at last-obs week (last year)
        ref_last = last_date - pd.Timedelta(days=364)
        seasonal_last = find_closest(df, ref_last, tolerance_days=14)

        if (seasonal_target is not None
                and seasonal_last is not None
                and seasonal_last > 0):
            growth = seasonal_target / seasonal_last
            forecast = last_value * growth
        else:
            # Fallback: persistence
            forecast = last_value
    else:
        # Long-lag branch: annual analogue (same as parent)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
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
```