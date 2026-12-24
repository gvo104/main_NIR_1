

```python
#!/usr/bin/env python3
"""
Stabilized reference points for seasonal ratio scaling for weekly California
influenza hospital admissions.

Mechanism:
- Short-gap case (gap_days <= 28, n >= 3):
  1. Compute target_prior = target_end_date - 364 days. Find all rows in df
     where |date - target_prior| <= 14 days. If any exist, A = mean of their
     admissions; else A = None.
  2. Compute last_prior = last_date - 364 days. Find all rows in df where
     |date - last_prior| <= 14 days. If any exist, B = mean of their admissions;
     else B = None.
  3. If A is not None and B is not None and B > 0: forecast = last_obs * (A / B).
  4. Else: forecast = last_obs (persistence).

- Long-gap case (gap_days > 28 or n < 3): 50/50 blend of the annual-analogue
  observation (closest to target_end_date - 364 days within 14 days) with the
  mean of all same-calendar-month observations across all available years.

The key improvement over the parent (n044): instead of averaging multiple
cross-position YoY ratios (which destroys the seasonal trajectory signal),
we stabilize the reference points A and B themselves by averaging all
observations within a 14-day window of each reference date. This preserves
the trajectory information encoded in A/B while reducing sensitivity to a
single anomalous week.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def find_all_in_window(df, target_date, window_days=14):
    """Find all observations in df within window_days of target_date.
    Returns list of admissions values, or empty list if none found."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=window_days)
    return df.loc[mask, "admissions"].tolist()


def find_closest_obs(df, target_date, window_days=14):
    """Find the observation in df closest to target_date within window_days.
    Returns the admissions value or None if no observation is within the window."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=window_days):
        return float(df["admissions"].iloc[idx])
    return None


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
        # Short-gap: Stabilized reference points for seasonal ratio
        target_prior = target_end_date - pd.Timedelta(days=364)
        last_prior = last_date - pd.Timedelta(days=364)

        a_vals = find_all_in_window(df, target_prior, window_days=14)
        b_vals = find_all_in_window(df, last_prior, window_days=14)

        A = float(np.mean(a_vals)) if len(a_vals) > 0 else None
        B = float(np.mean(b_vals)) if len(b_vals) > 0 else None

        if A is not None and B is not None and B > 0:
            forecast = last_obs * (A / B)
        else:
            forecast = last_obs
    else:
        # Long-gap: blend annual analogue with multi-year seasonal mean
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        analogue = find_closest_obs(df, target_minus_364, window_days=14)

        if analogue is None:
            k = min(4, n)
            analogue = float(df["admissions"].iloc[-k:].mean())

        target_month = target_end_date.month
        same_month_mask = df["date"].dt.month == target_month
        same_month_rows = df[same_month_mask]

        if len(same_month_rows) >= 2:
            seasonal_mean = float(same_month_rows["admissions"].mean())
        else:
            seasonal_mean = analogue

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