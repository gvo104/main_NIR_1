

```python
"""
1-Step Trend with Light Seasonal Anchor for Weekly California Flu Admissions

Mechanism:
- When target_lag_days <= 28 and len(df) >= 3 (short-lag branch):
  1. Fit OLS to the last min(6, len(df)) observations using x = arange(n).
  2. Extrapolate exactly 1 step beyond the last observation index:
     trend_1step = intercept + slope * n
  3. Compute seasonal_naive: find the row closest to (target_end_date - 364 days).
     If within ±14 days, use its value. Otherwise, use the mean of the nearest
     rows on either side. If len(df) < 53, use day-of-year matching with ±10 day
     wrap-around tolerance.
  4. prediction = 0.8 * trend_1step + 0.2 * seasonal_naive
     (or trend_1step alone if seasonal_naive is None).

- When target_lag_days > 28 (long-lag branch):
  Use seasonal_naive as computed above. If None, use mean of all admissions.

- Fallback: if len(df) < 3, prediction = mean of all admissions.

- Clamp: prediction = max(0, prediction). If not finite, set to 0.

Deviation from parent: Changed from 0.5/0.5 blend with variable-step
extrapolation (steps = max(1, target_lag_days // 7)) to a 0.8/0.2 blend with
fixed 1-step extrapolation. The 1-step avoids overshoot during peak/decline
periods, and the 0.8 weight on trend preserves the trend signal while the
0.2 seasonal anchor provides stabilization without diluting the trend.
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
        # Short-lag: 1-step trend with light seasonal anchor
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # 1-step extrapolation: exactly 1 step beyond last observation index (n-1)
        trend_1step = intercept + slope * n

        # Compute seasonal naive
        seasonal_naive = compute_seasonal_naive(df, target_end_date)

        if seasonal_naive is not None:
            prediction = 0.8 * trend_1step + 0.2 * seasonal_naive
        else:
            prediction = trend_1step
    else:
        # Long-lag or insufficient data: seasonal naive
        if len(df) >= 3:
            seasonal_naive = compute_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows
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