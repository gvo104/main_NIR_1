

```python
#!/usr/bin/env python3
"""
Multi-year seasonal analog with level adjustment for weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) Find ly_t = closest row to target-364d within 21d;
     find 2y_t = closest row to target-728d within 21d.
  b) seasonal_base = mean of found values (1 or 2).
  c) Compute avg_cur = mean(last 4 admissions).
  d) For each of the last 4 rows, find the closest history row to
     (row_date - 364d) within 7 days. avg_ly = mean of those found values.
  e) If avg_ly > 0: level_ratio = avg_cur / avg_ly;
     forecast = seasonal_base * level_ratio.
  f) Else: forecast = seasonal_base.

- Long-lag (gap > 28 days):
  a) Find 1y_analog = closest to target-364d within 14d.
  b) Find 2y_analog = closest to target-728d within 14d.
  c) forecast = mean of found analogues.
  d) If none found: median of last 4.

- Fallback: If no seasonal reference found at all, use last_admissions.

Deviation from parent: Instead of a single-year ratio applied to the last
observation (short-lag) or a single annual analogue (long-lag), we average
analogues from two years back (364d and 728d) to reduce variance when
individual flu seasons are atypically strong or weak. For short-lag, the
level adjustment uses the ratio of current 4-week mean to last-year 4-week
mean, which is more stable than a single-point ratio.

Control check: target_end_date=2024-11-16, last_date=2024-04-27,
gap=203 days (long-lag branch).
  1y_analog: closest to 2023-11-18 within 14d -> 360
  2y_analog: closest to 2022-11-19 within 14d -> found in 83-row history
  forecast = mean(360, 2y_analog_value), expected in [100, 500].
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: multi-year seasonal analog with level adjustment

        # Step a: Find seasonal references at target date
        ly_t_date = target_end_date - pd.Timedelta(days=364)
        two_y_t_date = target_end_date - pd.Timedelta(days=728)

        ly_t_val = find_closest_value(df, ly_t_date, max_days=21)
        two_y_t_val = find_closest_value(df, two_y_t_date, max_days=21)

        # Step b: seasonal_base = mean of found values
        found_vals = [v for v in [ly_t_val, two_y_t_val] if v is not None]

        if not found_vals:
            # No seasonal reference found at all - fallback
            forecast = last_admissions
            forecast = max(0.0, forecast)
            if not np.isfinite(forecast):
                forecast = 0.0
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": forecast}, f)
            return

        seasonal_base = float(np.mean(found_vals))

        # Step c: avg_cur = mean of last 4 admissions
        n_recent = min(4, len(df))
        recent = df.iloc[-n_recent:]
        avg_cur = float(recent["admissions"].mean())

        # Step d: Find same 4-week window last year
        # For each of the last 4 rows, find closest row to (row_date - 364d) within 7d
        ly_values = []
        for _, row in recent.iterrows():
            target_d = row["date"] - pd.Timedelta(days=364)
            val = find_closest_value(df, target_d, max_days=7)
            if val is not None:
                ly_values.append(val)

        if ly_values:
            avg_ly = float(np.mean(ly_values))
        else:
            avg_ly = 0.0

        # Step e/f: level adjustment
        if avg_ly > 0:
            level_ratio = avg_cur / avg_ly
            forecast = seasonal_base * level_ratio
        else:
            forecast = seasonal_base

    else:
        # Long-lag: multi-year seasonal analog

        # Step a: 1y_analog
        one_y_date = target_end_date - pd.Timedelta(days=364)
        one_y_val = find_closest_value(df, one_y_date, max_days=14)

        # Step b: 2y_analog
        two_y_date = target_end_date - pd.Timedelta(days=728)
        two_y_val = find_closest_value(df, two_y_date, max_days=14)

        # Step c: mean of found analogues
        found_analogs = [v for v in [one_y_val, two_y_val] if v is not None]
        if found_analogs:
            forecast = float(np.mean(found_analogs))
        else:
            # Step d: median of last 4
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```