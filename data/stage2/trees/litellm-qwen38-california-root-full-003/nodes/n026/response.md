

```python
"""
Blend Linear Trend with Seasonal Naive for Short-Lag Origins

Mechanism:
- When the target date is within 28 days of the last observation (short-lag,
  target_lag_days <= 28) and at least 3 observations are available:
  1. Compute trend_pred: fit OLS to the last min(6, len(df)) observations,
     extrapolate to predict_x = n + (steps - 1) where steps = max(1, target_lag_days // 7).
  2. Compute seasonal_naive: find the row closest to (target_end_date - 364 days)
     with ±14 day tolerance. If found within tolerance, use its value. Otherwise,
     use the mean of the nearest rows on either side. If history has fewer than 53
     rows, use day-of-year matching with ±10 day wrap-around tolerance.
  3. prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
  Fallback: if seasonal_naive cannot be computed (no matching row at all),
  use trend_pred alone.

- When the target date is more than 28 days from the last observation (long-lag),
  retain the parent's seasonal naive logic unchanged.

- If fewer than 3 rows available, use the mean of all rows.

Applicability:
- The blend dampens the overshoot of linear trend extrapolation during flu
  peak/decline by anchoring with the prior-year same-calendar-position value.
- This is particularly effective on short-lag origins where the parent's
  2-step extrapolation can be too aggressive.

Deviation from planner direction: None. The implementation follows the
direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def compute_seasonal_naive(df, target_end_date):
    """Compute seasonal naive prediction from history. Returns None if not computable."""
    if len(df) == 0:
        return None

    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) >= 53:
        # Main path: find the row closest to target_minus_52w
        date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
        closest_idx = date_diff_days.idxmin()
        closest_diff = int(date_diff_days.loc[closest_idx])

        if closest_diff <= 14:
            return float(df.loc[closest_idx, "admissions"])
        else:
            # No row within ±14 days: use mean of nearest rows on either side
            before = df[df["date"] < target_minus_52w]
            after = df[df["date"] > target_minus_52w]

            if len(before) > 0 and len(after) > 0:
                val_before = float(before.iloc[-1]["admissions"])
                val_after = float(after.iloc[0]["admissions"])
                return (val_before + val_after) / 2.0
            elif len(before) > 0:
                return float(before.iloc[-1]["admissions"])
            elif len(after) > 0:
                return float(after.iloc[0]["admissions"])
            else:
                return None
    else:
        # Fallback for shorter history: day-of-year matching with wrap-around
        target_doy = target_end_date.dayofyear
        df_doy = df["date"].dt.dayofyear
        doy_diff = (df_doy - target_doy).abs()
        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

        mask = doy_diff_wrapped <= 10
        if mask.sum() > 0:
            return float(df.loc[mask, "admissions"].mean())
        else:
            return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: blend trend with seasonal naive
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        trend_pred = intercept + slope * predict_x

        # Compute seasonal naive
        seasonal_naive = compute_seasonal_naive(df, target_end_date)

        if seasonal_naive is not None:
            prediction = 0.5 * trend_pred + 0.5 * seasonal_naive
        else:
            prediction = trend_pred
    else:
        # Long-lag or insufficient data: seasonal naive (parent logic unchanged)
        if len(df) >= 3:
            seasonal_naive = compute_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows (shouldn't occur given data ranges)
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