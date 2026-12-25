

```python
"""
Trend-seasonal blend for short-lag, annual analogue for long-lag.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days > 28 (long-lag branch): use the parent's annual analogue logic
  unchanged (ref_date = target_end_date - 364 days, closest row within ±14 days,
  fallback to month median, then overall median).
- If lag_days <= 28 (short-lag branch):
  1) Compute momentum_forecast exactly as the parent does:
     - ref_target = target_end_date - 364 days; find closest row within ±14 days → seasonal_target
     - ref_last = last_obs_date - 364 days; find closest row within ±14 days → seasonal_last
     - If both found and seasonal_last > 0: momentum = last_value * (seasonal_target / seasonal_last)
     - Fallback: persistence (last_value)
  2) Compute trend_forecast:
     - Take the last min(8, n) weekly values from history (n = total rows)
     - If n >= 4: fit OLS linear regression with x = 0..k-1, y = values,
       extrapolate to x = k → trend_forecast
     - If n < 4: trend_forecast = momentum_forecast
  3) forecast = 0.5 * trend_forecast + 0.5 * momentum_forecast
  4) Clip to nonnegative and ensure finite.

Rationale: In the short-lag case, influenza admissions often show seasonal
acceleration. The linear trend captures the current trajectory (e.g., rapid
ramp-up), while the seasonal momentum captures last year's pattern at the
same point in the season. A 50/50 blend hedges against either mechanism
being wrong and reduces MAE when the current season's rate of change differs
from last year's.

Control check (sample_id n047):
- last_date = 2024-11-09, target_end_date = 2024-11-23, lag_days = 14 (short-lag)
- last_value = 55
- ref_target = 2023-11-25 → seasonal_target = 178
- ref_last = 2023-11-11 → seasonal_last = 88
- momentum_forecast = 55 * (178/88) ≈ 111.25
- Last 6 values (as shown in recent_rows): [7, 0, 5, 7, 15, 55]
  (with 111 rows, we'd actually take last 8, but the 6 shown give the same
  qualitative result)
- OLS on [7,0,5,7,15,55]: slope ≈ 8.2, intercept ≈ -5.7, extrapolate to x=6 → ≈ 43.5
- forecast = 0.5*43.5 + 0.5*111.25 ≈ 77.4 (between 40 and 120 ✓)
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date, tolerance_days=14):
    """Find the admissions value of the row in df closest to target_date
    within tolerance_days. Returns None if no row is within tolerance."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=tolerance_days)
    if mask.any():
        idx = date_diffs[mask].idxmin()
        return float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    n = len(df)

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days > 28:
        # Long-lag branch: annual analogue (same as parent)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
            ref_month = ref_date.month
            ref_year = ref_date.year
            month_mask = (df["date"].dt.month == ref_month) & (
                df["date"].dt.year == ref_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Fallback 2: overall median of history
                forecast = float(df["admissions"].median())
    else:
        # Short-lag branch: trend-seasonal blend
        last_value = float(df["admissions"].iloc[-1])

        # Step 1: Compute momentum_forecast (same as parent)
        ref_target = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_closest(df, ref_target, tolerance_days=14)

        ref_last = last_date - pd.Timedelta(days=364)
        seasonal_last = find_closest(df, ref_last, tolerance_days=14)

        if (
            seasonal_target is not None
            and seasonal_last is not None
            and seasonal_last > 0
        ):
            growth = seasonal_target / seasonal_last
            momentum_forecast = last_value * growth
        else:
            # Fallback: persistence
            momentum_forecast = last_value

        # Step 2: Compute trend_forecast
        k = min(8, n)
        if n >= 4:
            recent_values = df["admissions"].iloc[-k:].values.astype(float)
            x = np.arange(k, dtype=float)
            y = recent_values

            # OLS: y = a + b*x
            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx > 0:
                b = Sxy / Sxx
                a = y_mean - b * x_mean
                # Extrapolate to x = k (one step beyond the last observed)
                trend_forecast = a + b * k
            else:
                # All x values are the same (shouldn't happen with k>=4)
                trend_forecast = momentum_forecast
        else:
            # Not enough data for a meaningful trend
            trend_forecast = momentum_forecast

        # Step 3: Blend
        forecast = 0.5 * trend_forecast + 0.5 * momentum_forecast

    # Step 4: Clip to nonnegative and ensure finite
    forecast = max(0.0, float(forecast))

    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```