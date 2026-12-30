

```python
#!/usr/bin/env python3
"""
Linear Trend with Seasonal Anchor: one-week-ahead forecasting of weekly
Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag):
  1. Take the last min(6, len(df)) observations.
  2. Fit a linear trend y = slope*x + intercept via np.polyfit on (x=0..n-1, y=admissions).
  3. Compute trend = max(0, slope * x_target + intercept) where
     x_target = (target_end_date - first_window_date).days / 7.
  4. Find seasonal analogue: observation in df closest to (target_end_date - 364 days)
     within ±14 days.
  5. If seasonal found: forecast = 0.6 * trend + 0.4 * seasonal.
     Else: forecast = trend.
- If lag_days > 28 (long-lag): use annual analogue logic:
  Find observation closest to (target_end_date - 364 days) within ±7 days,
  else ±14 days, else median of same month prior year, else overall median.
- Fallbacks: if len(df)==0, forecast=0. If len(df)==1, forecast=that value.
- Clamp all forecasts to max(0, value).

This replaces the parent's log-linear exponential branch with a linear trend,
which is a more stable estimate of short-term momentum and avoids the
exponential's overshoot during ramp-up weeks when absolute values are small.
"""

import json
import os
import numpy as np
import pandas as pd


def _linear_trend_blend(df, target_end_date):
    """Linear trend on last 6 observations blended 0.6/0.4 with seasonal anchor."""
    n = min(6, len(df))
    window = df.iloc[-n:].reset_index(drop=True)
    y = window["admissions"].values.astype(float)
    first_date = window.iloc[0]["date"]
    x = np.arange(n, dtype=float)

    # Fit linear trend
    try:
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs
        x_target = (target_end_date - first_date).days / 7.0
        trend = slope * x_target + intercept
        trend = max(0.0, float(trend))
    except Exception:
        trend = max(0.0, float(df.iloc[-1]["admissions"]))

    # Find seasonal analogue: closest to (target_end_date - 364 days) within ±14 days
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=14)

    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        seasonal = float(df.loc[closest_idx, "admissions"])
        forecast = 0.6 * trend + 0.4 * seasonal
    else:
        forecast = trend

    return max(0.0, float(forecast))


def _long_lag_forecast(df, target_end_date):
    """Long-lag: annual analogue logic."""
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - anchor).abs()

    # Try ±7 days first
    mask_7 = date_diffs <= pd.Timedelta(days=7)
    if mask_7.any():
        candidates = df[mask_7]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    else:
        # Try ±14 days
        mask_14 = date_diffs <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14]
            closest_idx = (candidates["date"] - anchor).abs().idxmin()
            return float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: median of observations in the same month of the prior year
            target_month = target_end_date.month
            prior_year = target_end_date.year - 1

            month_mask = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prior_year
            )
            if month_mask.any():
                return float(df.loc[month_mask, "admissions"].median())
            else:
                # Last resort: overall median
                return float(df["admissions"].median()) if len(df) > 0 else 0.0


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    elif len(df) == 1:
        forecast = max(0.0, float(df.iloc[-1]["admissions"]))
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: linear trend with seasonal anchor
            forecast = _linear_trend_blend(df, target_end_date)
        else:
            # Long-lag: annual analogue
            forecast = _long_lag_forecast(df, target_end_date)
            forecast = max(0.0, float(forecast))

    # Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```