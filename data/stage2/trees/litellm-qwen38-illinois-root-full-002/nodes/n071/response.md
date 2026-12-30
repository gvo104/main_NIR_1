

```python
"""
3-Week Smoothed Seasonal Ratio for Short-Lag: weekly Illinois influenza hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. Find analogue_at_target: mean admissions of the 3 rows closest to (target_end_date - 365 days)
  2. Find analogue_at_last: mean admissions of the 3 rows closest to (last_date - 365 days)
  3. If either is None or analogue_at_last <= 5, fall back to last_obs (persistence)
  4. Otherwise compute ratio = analogue_at_target / analogue_at_last
  5. Compute trend: find the observation closest to (last_date - 28 days); call its value obs_4w.
     If n >= 5, trend = (last_obs - obs_4w) / 4.0. If n < 5, set trend = 0.
  6. Determine weight:
     - If (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9): weight = 0.65
       (trend and ratio agree in direction → higher confidence in seasonal signal)
     - Elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1): weight = 0.35
       (trend and ratio disagree → dampen the seasonal signal)
     - Else: weight = 0.5 (neutral)
  7. prediction = last_obs * (1.0 + weight * (ratio - 1.0))

- For target_lag_days > 30 (long lag):
  - prediction = single-row annual analogue at (target_end_date - 365 days), fallback to last_obs

- Clamp to max(0, prediction); if not finite, set 0.

Deviation from parent: The short-lag branch now uses the mean of the 3 nearest rows
instead of a single nearest row for both analogue lookups. This reduces variance in
the ratio estimate, making the adaptive weight less likely to be triggered by a
noisy single-week observation. The long-lag branch is unchanged.

Check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14 days
  analogue_target_date = 2023-11-23 -> 3 nearest rows mean (includes 2023-11-25=102)
  analogue_last_date   = 2023-11-09 -> 3 nearest rows mean (includes 2023-11-11=54)
  Smoothed ratio remains > 1 (target is later in rising season)
  obs_4w: closest to (2024-11-09 - 28d) = 2024-10-12 -> 1
  trend = (34 - 1) / 4.0 = 8.25
  trend > 2 and ratio > 1.1 → weight = 0.65
  prediction = 34 * (1.0 + 0.65 * (ratio - 1.0)) > 34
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
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_date).days

    def find_analogue(target_date):
        """Return the admission value of the observation closest to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        idx = date_diffs.idxmin()
        return float(df["admissions"].iloc[idx])

    def find_analogue_smooth(target_date, k=3):
        """Return the mean admissions of the k nearest rows to target_date.
        Returns None if df is empty."""
        if len(df) == 0:
            return None
        date_diffs = (df["date"] - target_date).abs()
        sorted_idx = date_diffs.sort_values().index
        k_actual = min(k, len(df))
        return float(df["admissions"].iloc[sorted_idx[:k_actual]].mean())

    if target_lag_days <= 30:
        # Short lag: smoothed seasonal ratio with trend-confirmed adaptive damping
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue_smooth(analogue_target_date, 3)
        analogue_at_last = find_analogue_smooth(analogue_last_date, 3)

        if analogue_at_target is None or analogue_at_last is None:
            # Fallback: no rows available for analogue lookup
            prediction = last_obs
        elif analogue_at_last <= 5:
            # Small/zero denominator: persistence fallback
            prediction = last_obs
        else:
            ratio = analogue_at_target / analogue_at_last

            # Compute 4-week trend
            trend_target_date = last_date - pd.Timedelta(days=28)
            date_diffs = (df["date"] - trend_target_date).abs()
            idx_4w = date_diffs.idxmin()
            obs_4w = float(df["admissions"].iloc[idx_4w])

            if n >= 5:
                trend = (last_obs - obs_4w) / 4.0
            else:
                trend = 0.0

            # Determine adaptive weight
            if (trend > 2 and ratio > 1.1) or (trend < -2 and ratio < 0.9):
                weight = 0.65
            elif (trend > 2 and ratio < 0.9) or (trend < -2 and ratio > 1.1):
                weight = 0.35
            else:
                weight = 0.5

            prediction = last_obs * (1.0 + weight * (ratio - 1.0))
    else:
        # Long lag (> 30 days): use annual analogue directly (single row)
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_at_target = find_analogue(analogue_target_date)

        if analogue_at_target is None:
            prediction = last_obs
        else:
            prediction = analogue_at_target

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```