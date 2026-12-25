

```python
"""
Smoothed Multi-Week Seasonal Anchor for Weekly California Influenza Hospital Admissions

Mechanism:
- Computes a smoothed seasonal estimate by averaging the 3 closest weeks around
  target_end_date - 364 days with inverse-distance weights w_i = 1/(1 + diff_i/7.0).
  This reduces variance in the seasonal reference compared to a single-point naive.
- Short-lag (target_lag_days <= 28): blends a 1-step OLS trend extrapolation
  (80%) with the smoothed seasonal anchor (20%).
- Long-lag (target_lag_days > 28): uses the smoothed seasonal anchor directly.
- Fallbacks handle edge cases (insufficient history, no rows near the seasonal
  reference date).

Applicability:
- Particularly benefits long-lag origins (161-203 days) where the seasonal
  estimate is the sole predictor and a single noisy week could dominate.
- On short-lag origins, the 80/20 blend gives the trend primary weight while
  the smoothed seasonal provides a stabilizing anchor.

Deviation from planner direction: None. Implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def compute_smoothed_seasonal(df, target_end_date):
    """
    Compute smoothed seasonal estimate using top-3 closest rows to target-364
    with inverse-distance weights. Returns None if not computable.
    """
    if len(df) == 0:
        return None

    if len(df) < 3:
        return float(df["admissions"].mean())

    target_minus_52w = target_end_date - timedelta(days=364)

    # Compute absolute day difference for each row
    date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()

    # Sort by date_diff ascending, take top 3
    sorted_idx = date_diff_days.sort_values().index[:3]
    top3 = df.loc[sorted_idx]
    top3_diffs = date_diff_days.loc[sorted_idx].values.astype(float)

    # Check if closest row is within ±21 days
    min_diff = top3_diffs[0]

    if min_diff <= 21:
        # Weighted average with inverse-distance weights
        weights = 1.0 / (1.0 + top3_diffs / 7.0)
        values = top3["admissions"].values.astype(float)
        smoothed = np.sum(weights * values) / np.sum(weights)
        return float(smoothed)
    else:
        # Fallback to parent logic: mean of nearest rows on either side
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
            # Day-of-year matching with wrap-around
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

    # Compute smoothed seasonal
    smoothed_seasonal = compute_smoothed_seasonal(df, target_end_date)

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: blend trend with smoothed seasonal
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # 1-step ahead prediction (x = n is one step beyond last observed x = n-1)
        trend_1step = intercept + slope * n

        if smoothed_seasonal is not None:
            prediction = 0.8 * trend_1step + 0.2 * smoothed_seasonal
        else:
            prediction = trend_1step
    else:
        # Long-lag or insufficient data: use smoothed seasonal
        if smoothed_seasonal is not None:
            prediction = smoothed_seasonal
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