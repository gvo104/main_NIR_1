

```python
"""
Trend-Confirmed Adaptive Damping for weekly Illinois influenza hospital admissions.

Mechanism:
- For target_lag_days <= 30 (short lag):
  1. Find analogue_at_target: admissions of the row closest to (target_end_date - 365 days)
  2. Find analogue_at_last: admissions of the row closest to (last_date - 365 days)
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
  - prediction = analogue_at_target (annual analogue directly), fallback to last_obs

- Clamp to max(0, prediction); if not finite, set 0.

Rationale: When the recent 4-week trend direction agrees with the seasonal ratio
direction, the seasonal signal is more reliable and increasing the ratio weight
from 0.5 to 0.65 better tracks accelerating or decelerating seasons. When they
disagree, reducing the weight to 0.35 protects against a misleading ratio.

Check trace:
  target_end_date=2024-11-23, last_date=2024-11-09, last_obs=34, lag=14 days
  analogue_target_date = 2023-11-23 -> closest row 2023-11-25 -> 102
  analogue_last_date   = 2023-11-09 -> closest row 2023-11-11 -> 54
  54 > 5, ratio = 102/54 = 1.8889
  obs_4w: closest to (2024-11-09 - 28d) = 2024-10-12 -> 1
  trend = (34 - 1) / 4.0 = 8.25
  trend > 2 and ratio > 1.1 → weight = 0.65
  prediction = 34 * (1.0 + 0.65 * (1.8889 - 1.0)) = 34 * 1.5778 ≈ 53.65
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

    if target_lag_days <= 30:
        # Short lag: trend-confirmed adaptive damping
        analogue_target_date = target_end_date - pd.Timedelta(days=365)
        analogue_last_date = last_date - pd.Timedelta(days=365)

        analogue_at_target = find_analogue(analogue_target_date)
        analogue_at_last = find_analogue(analogue_last_date)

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
        # Long lag (> 30 days): use annual analogue directly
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