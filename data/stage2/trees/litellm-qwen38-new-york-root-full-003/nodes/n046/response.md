

```python
"""
Multi-week level ratio for seasonal scaling.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28 (long-lag branch): annual analogue logic (same as parent).
  ref_date = target_end_date - 364 days; closest row within ±14 days;
  fallback to month median, then overall median.
- If lag_days <= 28 (short-lag branch):
  1. Take the last 3 weeks in history (by date).
  2. For each week i, compute ref_i = week_date_i - 364 days and find the
     closest history row within ±14 days to get last_year_value_i.
  3. For each pair where last_year_value_i > 0, compute ratio_i = current_value_i / last_year_value_i.
  4. If at least 1 valid ratio exists, avg_ratio = mean(ratios).
  5. Find seasonal_target = value closest to target_end_date - 364 days within ±14 days.
  6. forecast = seasonal_target * avg_ratio.
  Fallbacks: if 0 valid ratios or seasonal_target is None, use persistence (last_value).
  Clip to nonnegative and ensure finite.

Rationale: Averaging the current-to-last-year level ratio over the last 3 weeks
reduces noise in the ratio estimate compared to a single-week ratio, improving
accuracy when individual weeks are at turning points or have small denominators.
Expected to reduce MAE on short-lag origins where the single-week ratio is unstable.

Trace of control input (issue_date=2024-11-13, target_end_date=2024-11-23):
- lag_days = 14 (short-lag branch)
- Last 3 weeks: 2024-11-09 (55), 2024-11-02 (15), 2024-10-26 (7)
- Ratios computed against last-year counterparts (e.g., 55/88=0.625 for first)
- seasonal_target: closest to 2023-11-24 within ±14 → 2023-11-25 (178)
- forecast = 178 * mean(available_ratios)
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
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: multi-week level ratio
        last_value = float(df["admissions"].iloc[-1])

        # Get last 3 weeks from history
        last_3 = df.tail(3).reset_index(drop=True)

        # Compute ratios for each of the last 3 weeks
        ratios = []
        for i in range(len(last_3)):
            week_date = last_3.loc[i, "date"]
            current_value = float(last_3.loc[i, "admissions"])
            ref_i = week_date - pd.Timedelta(days=364)
            last_year_value = find_closest(df, ref_i, tolerance_days=14)
            if last_year_value is not None and last_year_value > 0:
                ratios.append(current_value / last_year_value)

        # Find seasonal target (last year's value at target week)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest(df, ref_target, tolerance_days=14)

        if seasonal_target is not None and len(ratios) >= 1:
            avg_ratio = float(np.mean(ratios))
            forecast = seasonal_target * avg_ratio
        else:
            # Fallback: persistence
            forecast = last_value
    else:
        # Long-lag branch: annual analogue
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