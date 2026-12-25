

```python
#!/usr/bin/env python3
"""
Horizon-aware 4-week trend plus seasonal ratio for weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) Compute h_weeks = (target_end_date - last_date).days / 7.0
  b) Take the last up to 4 rows from history.
  c) If at least 2 rows exist, compute the deterministic least-squares slope
     of admissions versus (date - last_date).days / 7.
  d) local_fc = last_admissions + slope * h_weeks, clipped to >= 0.
  e) Compute last_year_target = target_end_date - 364 days
     and last_year_current = last_date - 364 days.
  f) Find the closest history rows within 21 days of each anchor.
  g) If both found and ly_current_val > 0:
     ratio = ly_target_val / ly_current_val
     seasonal_fc = last_admissions * ratio
     forecast = 0.6 * seasonal_fc + 0.4 * local_fc
  h) Otherwise: forecast = local_fc
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364 days)
  as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Deviation from parent: The trend component uses a 4-week least-squares slope
scaled by the actual horizon in weeks (h_weeks), rather than a fixed one-week
beta of 0.3. This better captures multi-week momentum when admissions are
trending, while retaining the seasonal ratio for calendar alignment.

Control check: With last=142 (2024-11-09), 4 rows (70,130,89,142),
gap=14 days, h_weeks=2.0, slope=17.5:
  local_fc = 142 + 17.5*2 = 177
  ly_target=459 (2023-11-25), ly_current=231 (2023-11-11)
  ratio = 459/231 ≈ 1.987
  seasonal_fc = 142 * 1.987 ≈ 282.1
  forecast = 0.6*282.1 + 0.4*177 ≈ 240.1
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
        # Short-lag: 4-week local trend + seasonal ratio blend

        # Compute horizon in weeks
        h_weeks = max(0.0, (target_end_date - last_date).days / 7.0)

        # Compute local trend using last up to 4 rows
        n_recent = min(4, len(df))
        recent = df.iloc[-n_recent:]

        if len(recent) >= 2:
            # Least-squares slope of admissions vs (date - last_date).days / 7
            x = ((recent["date"] - last_date).dt.days / 7.0).values.astype(float)
            y = recent["admissions"].values.astype(float)

            x_mean = x.mean()
            y_mean = y.mean()

            ss_xy = np.sum((x - x_mean) * (y - y_mean))
            ss_xx = np.sum((x - x_mean) ** 2)

            if ss_xx > 0:
                slope = ss_xy / ss_xx
            else:
                slope = 0.0
        else:
            slope = 0.0

        local_fc = last_admissions + slope * h_weeks
        if not np.isfinite(local_fc):
            local_fc = last_admissions
        local_fc = max(0.0, local_fc)

        # Compute seasonal ratio component
        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * local_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = local_fc
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            # Fallback: median of last 4 observations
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