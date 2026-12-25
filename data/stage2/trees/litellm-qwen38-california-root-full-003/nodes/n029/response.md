

```python
"""
Damped Trend Extrapolation (φ=0.85) blended with Seasonal Naive Anchor

Mechanism:
- Short-lag branch (target within 28 days of last observation, >= 3 rows):
  1. Fit OLS linear regression to the last 6 observations (minimum 3).
  2. Compute damped trend prediction: steps = target_lag_days // 7,
     x_pred = (n - 1) + sum(phi**k for k in 1..steps) where phi = 0.85.
     This reduces the effective multi-step slope, preventing overshoot
     when the series is decelerating near a seasonal peak.
     For steps=0, x_pred = n-1 (prediction equals last observation).
  3. Compute seasonal naive: find the row closest to target_end_date - 364 days
     with ±14 day tolerance.
  4. If seasonal row found: prediction = 0.5 * trend_pred + 0.5 * seasonal_naive.
     If not found: use pure trend prediction.
  5. If fewer than 3 rows for trend: use seasonal naive alone; if no seasonal
     match, use mean of all rows.

- Long-lag branch (target more than 28 days from last observation):
  Seasonal naive with ±14 day tolerance, falling back to interpolation between
  nearest rows, day-of-year matching, or overall mean (same as parent).

Applicability:
- During active flu seasons, pure trend extrapolation can overshoot (near peak)
  or undershoot (still rising toward a high peak). The damping factor φ=0.85
  reduces the effective multi-step slope by ~21% for a 2-week horizon,
  preventing overshoot while preserving directional signal. The seasonal naive
  provides a robust anchor from prior-year intensity. The 50/50 blend hedges
  against both over- and under-prediction from either method alone.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def find_seasonal_naive(df, target_end_date):
    """Find the seasonal naive value: row closest to target - 364 days, ±14 day tolerance.
    Returns None if no row is within tolerance."""
    target_minus_52w = target_end_date - timedelta(days=364)

    if len(df) == 0:
        return None

    date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
    closest_idx = date_diff_days.idxmin()
    closest_diff = int(date_diff_days.loc[closest_idx])

    if closest_diff <= 14:
        return float(df.loc[closest_idx, "admissions"])
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28 and len(df) >= 3:
            # Short-lag: damped trend + seasonal naive blend
            n = min(6, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)
            x = np.arange(n, dtype=float)

            # OLS: y = intercept + slope * x
            slope, intercept = np.polyfit(x, y, 1)

            # Damped trend: account for actual multi-week lag with damping
            steps = max(0, target_lag_days // 7)
            phi = 0.85
            if steps == 0:
                x_pred = n - 1
            else:
                damped_sum = sum(phi ** k for k in range(1, steps + 1))
                x_pred = (n - 1) + damped_sum

            trend_pred = intercept + slope * x_pred

            # Seasonal naive anchor
            seasonal_naive = find_seasonal_naive(df, target_end_date)

            if seasonal_naive is not None:
                prediction = 0.5 * trend_pred + 0.5 * seasonal_naive
            else:
                prediction = trend_pred

        elif target_lag_days <= 28 and len(df) < 3:
            # Fewer than 3 rows: use seasonal naive or mean
            seasonal_naive = find_seasonal_naive(df, target_end_date)
            if seasonal_naive is not None:
                prediction = seasonal_naive
            else:
                prediction = float(df["admissions"].mean())

        else:
            # Long-lag: seasonal naive (same logic as parent)
            if len(df) >= 3:
                seasonal_naive = find_seasonal_naive(df, target_end_date)
                if seasonal_naive is not None:
                    prediction = seasonal_naive
                elif len(df) >= 53:
                    # No row within ±14 days: interpolate between nearest rows
                    target_minus_52w = target_end_date - timedelta(days=364)
                    before = df[df["date"] < target_minus_52w]
                    after = df[df["date"] > target_minus_52w]

                    if len(before) > 0 and len(after) > 0:
                        val_before = float(before.iloc[-1]["admissions"])
                        val_after = float(after.iloc[0]["admissions"])
                        prediction = (val_before + val_after) / 2.0
                    elif len(before) > 0:
                        prediction = float(before.iloc[-1]["admissions"])
                    elif len(after) > 0:
                        prediction = float(after.iloc[0]["admissions"])
                    else:
                        prediction = float(df["admissions"].mean())
                else:
                    # Fallback for shorter history: day-of-year matching with wrap-around
                    target_doy = target_end_date.dayofyear
                    df_doy = df["date"].dt.dayofyear
                    doy_diff = (df_doy - target_doy).abs()
                    doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                    mask = doy_diff_wrapped <= 10
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].mean())
                    else:
                        prediction = float(df["admissions"].mean())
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