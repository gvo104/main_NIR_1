

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for weekly California influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3): Compute a year-over-year ratio
  that captures the seasonal trajectory at the current point in the season.
  Specifically:
    (1) A = observation closest to (target_end_date - 364 days) within 14 days
    (2) B = observation closest to (last_obs_date - 364 days) within 14 days
    (3) If both A and B are found and B > 0: forecast = last_obs * (A / B)
    (4) Fallback: persistence (last observation value) if either A or B is
        not found or B == 0.

  The ratio A/B encodes the seasonal shape: when the season is rising
  (A > B), the forecast scales up from the current level; when declining
  (A < B), it scales down. This directly captures acceleration or
  deceleration that a linear or damped trend would miss.

- Long-gap case (gap_days > 28 or n < 3): Use the parent's blend logic:
  50/50 blend of the annual-analogue observation (closest to target_end_date
  - 364 days within 14 days) with the mean of all same-calendar-month
  observations across all available years.

The forecast is clipped to be nonnegative and finite.

Deviation from parent: The parent used a damped OLS trend for the short-gap
case. This implementation replaces that with the seasonal ratio scaling as
specified by the direction. The long-gap fallback is preserved unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days
    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Seasonal ratio scaling
        # A: observation closest to (target_end_date - 364 days) within 14 days
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs_a = (df["date"] - target_minus_364).abs()
        idx_a = diffs_a.idxmin()
        min_diff_a = diffs_a.loc[idx_a]

        if min_diff_a <= pd.Timedelta(days=14):
            A = float(df["admissions"].iloc[idx_a])
        else:
            A = None

        # B: observation closest to (last_obs_date - 364 days) within 14 days
        last_obs_minus_364 = last_date - pd.Timedelta(days=364)
        diffs_b = (df["date"] - last_obs_minus_364).abs()
        idx_b = diffs_b.idxmin()
        min_diff_b = diffs_b.loc[idx_b]

        if min_diff_b <= pd.Timedelta(days=14):
            B = float(df["admissions"].iloc[idx_b])
        else:
            B = None

        if A is not None and B is not None and B > 0:
            forecast = last_obs * (A / B)
        else:
            # Fallback: persistence
            forecast = last_obs
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean (parent logic)

        # Step 1: Find annual analogue (closest to target_end_date - 364 days)
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            analogue = float(df["admissions"].iloc[idx])
        else:
            # No close annual analogue; use mean of last 4 observations
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        # Step 2: Find same-calendar-month observations
        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        # Step 3: Compute seasonal mean or fall back to analogue
        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            seasonal_mean = analogue

        # Step 4: Blend 50/50
        forecast = 0.5 * analogue + 0.5 * seasonal_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```