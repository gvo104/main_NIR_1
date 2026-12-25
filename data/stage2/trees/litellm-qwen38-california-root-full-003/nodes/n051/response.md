

```python
"""
Seasonal ratio adjustment for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag):
  a) seasonal_anchor = target_end_date - 364 days. Find the row in df with date
     closest to seasonal_anchor (within 14 days) -> S.
  b) prev_anchor = last_obs_date - 364 days. Find the row in df with date closest
     to prev_anchor (within 14 days) -> S_prev.
  c) If S_prev > 0 and S is found: prediction = S * (last_admissions / S_prev).
  d) If S_prev <= 0 or S not found: prediction = last_admissions (persistence).
- If target_lag_days > 28 (long-lag): use seasonal window logic (mean of rows
  within +/-14 days of target_end_date - 364).
- Fallback: if history is empty, prediction = 0.0.

Applicability: The year-over-year ratio of admissions at comparable seasonal
points is relatively stable. Scaling the seasonal anchor by the current-year
ratio projects the current level onto the expected seasonal trajectory,
capturing both magnitude and seasonal position. This is particularly useful
during the rising phase of flu season where persistence underestimates the
target because the season is still building.

Deviation from parent: The short-lag branch now uses the seasonal ratio
adjustment instead of simple persistence. The parent's persistence baseline
(MAE 516.05) underestimates targets during the rising phase because it doesn't
account for seasonal acceleration. The ratio approach captures this by scaling
last year's seasonal progression by the current year's relative level.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_closest_row(df, target_date, tolerance_days=14):
    """Find the admissions value in df with date closest to target_date within tolerance."""
    date_diff = (df["date"] - target_date).dt.days.abs()
    min_diff = date_diff.min()
    if min_diff > tolerance_days:
        return None
    closest_idx = date_diff.idxmin()
    return float(df.loc[closest_idx, "admissions"])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: seasonal ratio adjustment
            seasonal_anchor = target_end_date - timedelta(days=364)
            prev_anchor = last_obs_date - timedelta(days=364)

            S = find_closest_row(df, seasonal_anchor, tolerance_days=14)
            S_prev = find_closest_row(df, prev_anchor, tolerance_days=14)

            if S is not None and S_prev is not None and S_prev > 0:
                prediction = S * (last_admissions / S_prev)
            else:
                # Fallback to persistence
                prediction = last_admissions
        else:
            # Long-lag branch: seasonal window (parent's logic)
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                mask = date_diff_days <= 14
                selected = df[mask]

                if len(selected) >= 1:
                    prediction = float(selected["admissions"].mean())
                else:
                    closest_idx = date_diff_days.idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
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