

```python
"""
Trend-blended seasonal forecast for short-lag origins.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
  a) Compute ratio_forecast as in parent: last_obs/base_val * target_val,
     with fallback to last_obs (persistence).
  b) Fit OLS linear regression on the last min(6, len(history)) observations:
     x = integer week offset from first of these (0,1,2,...), y = admissions.
     Extrapolate to x = (target_end_date - last_obs_date).days / 7 + (n-1).
     trend_forecast = max(0, predicted_value).
  c) If n >= 3: forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast.
  d) If n < 3: forecast = ratio_forecast (fallback).
- If h > 4 (long-lag): use parent's annual analogue logic unchanged.
- Clip to max(0, forecast). Write to ./working/prediction.json.

Rationale: Blending a linear trend extrapolation (capturing within-season
momentum) with the ratio-adjusted seasonal forecast hedges between two failure
modes: the ratio method over-predicts when this year's growth is slower than
last year's, and the trend method under-predicts when growth is super-linear.
The 50/50 blend reduces MAE in both regimes.

Deviation note: The OLS is computed on equally-spaced week offsets (0,1,...,n-1)
rather than actual calendar dates, since the data is weekly and the gaps are
at most 7 days. This is equivalent to using calendar dates when the series is
complete, and provides a reasonable linear approximation when small gaps exist.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(history_dates, history_values, target_date, max_days=28):
    """Find the observation closest to target_date within max_days.

    Returns (value, found) where found is True if an observation within
    max_days exists.
    """
    date_diffs = (history_dates - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(history_values[idx]), True
    return None, False


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        admissions = history["admissions"].values.astype(float)
        dates = history["date"]

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: blend ratio-adjusted seasonal with linear trend

            # --- Part A: Ratio-adjusted seasonal forecast ---
            base_date = last_obs_date - pd.Timedelta(days=364)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)

            base_val, base_found = find_closest_obs(
                dates, admissions, base_date, max_days=28
            )
            target_val, target_found = find_closest_obs(
                dates, admissions, target_analogue_date, max_days=28
            )

            if base_found and target_found and base_val > 0:
                ratio = last_obs / base_val
                ratio_forecast = ratio * target_val
            else:
                # Fallback to persistence
                ratio_forecast = last_obs

            # --- Part B: Linear trend extrapolation ---
            n_points = min(6, len(history))
            recent_admissions = admissions[-n_points:]
            n = n_points

            x = np.arange(n, dtype=float)
            y = recent_admissions.astype(float)

            # Fit OLS: y = slope * x + intercept
            if n >= 2:
                x_mean = x.mean()
                y_mean = y.mean()
                sxx = np.sum((x - x_mean) ** 2)
                if sxx > 1e-12:
                    sxy = np.sum((x - x_mean) * (y - y_mean))
                    slope = sxy / sxx
                    intercept = y_mean - slope * x_mean
                else:
                    # Degenerate: all x identical (shouldn't happen with arange)
                    slope = 0.0
                    intercept = y_mean
            else:
                slope = 0.0
                intercept = y[0] if n == 1 else 0.0

            # Check for degenerate OLS (all y values identical)
            if np.all(y == y[0]):
                trend_forecast = float(y[0])
            else:
                # Extrapolate to target
                weeks_ahead = (target_end_date - last_obs_date).days / 7.0
                x_target = weeks_ahead + (n - 1)
                predicted = slope * x_target + intercept
                trend_forecast = max(0.0, predicted)

            # --- Part C: Blend ---
            if n >= 3:
                forecast = 0.5 * trend_forecast + 0.5 * ratio_forecast
            else:
                # Not enough points for reliable trend; use ratio only
                forecast = ratio_forecast

        else:
            # Long-lag: annual analogue (parent logic)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (history["date"] - target_analogue_date).abs()
            idx = date_diffs.idxmin()
            min_diff_days = date_diffs.iloc[idx].days

            if min_diff_days > 28:
                # Fallback to median if no close observation
                forecast = float(np.median(admissions))
            else:
                forecast = float(admissions[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```