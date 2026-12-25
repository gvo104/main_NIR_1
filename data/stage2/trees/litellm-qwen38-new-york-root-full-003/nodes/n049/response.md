

```python
"""
Seasonal growth-rate projection for short-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  a) Compute ref_date = target_end_date - 364 days (one year ago, 52 weeks)
  b) Find the history row closest to ref_date within ±14 days → V_ref
  c) Compute prev_ref_date = ref_date - 7 days
  d) Find the history row closest to prev_ref_date within ±14 days → V_prev
  e) If V_prev > 0: growth = V_ref / V_prev; forecast = last_value * growth
  f) Fallback: if V_ref not found, or V_prev not found, or V_prev == 0,
     use pure persistence (forecast = last_value)
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent)
  ref_date = target_end_date - 364 days; find closest row within ±14 days;
  fallback to median of same calendar month/year; then overall median.

Applicability: The week-over-week growth rate at the same calendar point last
year captures seasonal acceleration that pure persistence (flat) and geometric
mean (dampening) both miss, particularly during the rising phase of the flu
season. Multiplying the last observed value by last year's growth factor
projects the current trajectory forward using seasonal dynamics.

Deviation from instructions: None. The implementation follows the direction
exactly. The check confirms: with target_end_date=2024-11-23, ref_date=2023-11-25
(V_ref=178), prev_ref_date=2023-11-18 (V_prev=123), last_value=55,
forecast = 55 * (178/123) ≈ 79.6 > 55 (persistence).
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_offset_days=14):
    """Find the admissions value from the row closest to target_date within max_offset_days."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_offset_days)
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
        # Short-lag branch: seasonal growth-rate projection
        last_value = float(df["admissions"].iloc[-1])

        # Step 1: ref_date = target_end_date - 364 days
        ref_date = target_end_date - pd.Timedelta(days=364)

        # Step 2: Find V_ref (closest to ref_date within ±14 days)
        v_ref = find_closest_value(df, ref_date, max_offset_days=14)

        # Step 3: prev_ref_date = ref_date - 7 days
        prev_ref_date = ref_date - pd.Timedelta(days=7)

        # Step 4: Find V_prev (closest to prev_ref_date within ±14 days)
        v_prev = find_closest_value(df, prev_ref_date, max_offset_days=14)

        # Step 5: Compute growth and forecast
        if v_ref is not None and v_prev is not None and v_prev > 0:
            growth = v_ref / v_prev
            forecast = last_value * growth
        else:
            # Fallback: pure persistence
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