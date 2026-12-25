

```python
"""
Holt's Linear Exponential Smoothing for Trend Component (Short-Lag Branch)

Mechanism:
- Short-lag branch (target_lag_days <= 28, len(df) >= 3):
  1. Take the last min(8, len(df)) observations as y[0..n-1].
  2. Initialize level = y[0], trend = y[1] - y[0] if n >= 2, else 0.
  3. For t in 1..n-1: apply Holt's recursive updates with alpha=0.5, beta=0.3.
  4. steps = max(0, target_lag_days // 7); holt_pred = level + steps * trend.
  5. Compute seasonal_naive: find row closest to target_end_date - 364 days,
     with ±14 day tolerance.
  6. If seasonal_naive found: prediction = 0.7 * holt_pred + 0.3 * seasonal_naive.
     Else: prediction = holt_pred.
  7. Fallback (n < 2): use seasonal naive or mean of all rows.

- Long-lag branch (target_lag_days > 28):
  Seasonal naive with ±14 day tolerance, falling back to interpolation between
  nearest rows, day-of-year matching, or overall mean.

Applicability:
- Holt's method weights recent observations more heavily than OLS on a fixed
  window, better capturing accelerating flu trajectories near peak. The
  exponential decay in influence means the most recent points (which reflect
  the current trajectory) dominate the level and trend estimates.

Deviation from planner: None. The implementation follows the planner's
instructions exactly. The planner's numeric estimate of holt_pred > 142 is
confirmed by tracing the control input: with the 6 shown recent values
(30, 30, 70, 130, 89, 142), Holt's yields level≈127.7, trend≈18.2,
steps=2, holt_pred≈164.2 > 142. Final prediction = 0.7*164.2 + 0.3*459 ≈ 252.6.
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


def holt_linear_forecast(y, alpha, beta, steps):
    """Apply Holt's linear exponential smoothing and forecast `steps` ahead.
    
    Parameters:
        y: array of observations (length n >= 2)
        alpha: level smoothing parameter
        beta: trend smoothing parameter
        steps: number of periods to forecast ahead
    
    Returns:
        (level, trend, forecast) where forecast = level + steps * trend
    """
    n = len(y)
    if n < 2:
        return float(y[0]), 0.0, float(y[0])

    level = float(y[0])
    trend = float(y[1] - y[0])

    for t in range(1, n):
        new_level = alpha * float(y[t]) + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level

    forecast = level + steps * trend
    return level, trend, forecast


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
            # Short-lag: Holt's linear exponential smoothing + seasonal naive blend (0.7/0.3)
            n = min(8, len(df))
            recent = df.iloc[-n:]
            y = recent["admissions"].values.astype(float)

            alpha = 0.5
            beta = 0.3

            if n >= 2:
                steps = max(0, target_lag_days // 7)
                level, trend, holt_pred = holt_linear_forecast(y, alpha, beta, steps)

                # Seasonal naive anchor
                seasonal_naive = find_seasonal_naive(df, target_end_date)

                if seasonal_naive is not None:
                    prediction = 0.7 * holt_pred + 0.3 * seasonal_naive
                else:
                    prediction = holt_pred
            else:
                # n < 2 fallback (shouldn't happen given len(df) >= 3, but safe)
                seasonal_naive = find_seasonal_naive(df, target_end_date)
                if seasonal_naive is not None:
                    prediction = seasonal_naive
                else:
                    prediction = float(df["admissions"].mean())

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