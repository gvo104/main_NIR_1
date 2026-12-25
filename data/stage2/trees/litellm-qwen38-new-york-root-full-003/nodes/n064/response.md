

```python
#!/usr/bin/env python3
"""
OLS 6-week trend with 0.6/0.4 seasonal ratio blend for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days):
  (a) OLS trend: Take last min(6, len(df)) observations, fit y = a + b*x
      with x = 0..n-1 using manual least squares. Extrapolate to
      x_target = (n-1) + gap_days/7.0.
  (b) Seasonal ratio: last_obs * (seasonal_target / seasonal_last),
      fallback to last_obs if seasonal unavailable or denominator zero.
  (c) forecast = 0.6 * max(0, ols_extrapolation) + 0.4 * seasonal_ratio.
      If fewer than 3 observations, use seasonal_ratio directly.

- Medium lag (22-60 days): mean(last 3) * seasonal_ratio,
  fallback to mean(last 3) if seasonal data unavailable.

- Long lag (> 60 days): seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation from parent: Replaces Theil-Sen (median-of-slopes, 8-week window, 0.5/0.5)
with OLS (6-week window, 0.6/0.4). The hypothesis is that OLS captures genuine
epidemic acceleration better than Theil-Sen's over-smoothing, and the shorter
window makes the trend more responsive to recent phase changes. The 0.6 weight on
trend acknowledges that in the 14-day gap regime, recent momentum is a stronger
predictor than the seasonal ratio alone.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def ols_slope_intercept(x, y):
    """Compute OLS slope and intercept using manual least squares."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    if Sxx == 0:
        return 0.0, float(y_mean)
    Sxy = np.sum((x - x_mean) * (y - y_mean))
    slope = Sxy / Sxx
    intercept = y_mean - slope * x_mean
    return float(slope), float(intercept)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Compute seasonal analogue dates (52 weeks = 364 days)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_last_date = last_date - pd.Timedelta(days=364)

    # Find seasonal analogues with 14-day tolerance
    seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
    seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

    # Determine if seasonal ratio is usable
    seasonal_usable = (
        seasonal_analogue_target is not None
        and seasonal_analogue_last is not None
        and seasonal_analogue_last > 0
    )

    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # Seasonal ratio component
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            seasonal_ratio_forecast = last_obs * ratio
        else:
            seasonal_ratio_forecast = last_obs

        # OLS trend extrapolation (requires at least 3 observations)
        n_selected = min(6, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            slope, intercept = ols_slope_intercept(x, y)

            # Week offset from last observation to target
            week_offset = gap_days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = intercept + slope * x_target

            # Clip negative extrapolation to 0 before blending
            if trend_extrapolation < 0:
                trend_extrapolation = 0.0
        else:
            trend_extrapolation = None

        if trend_extrapolation is not None:
            forecast = 0.6 * trend_extrapolation + 0.4 * seasonal_ratio_forecast
        else:
            forecast = seasonal_ratio_forecast

    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean
    else:
        if seasonal_analogue_target is not None:
            forecast = seasonal_analogue_target
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```