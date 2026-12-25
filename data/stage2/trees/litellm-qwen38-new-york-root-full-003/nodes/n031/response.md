

```python
#!/usr/bin/env python3
"""
Theil-Sen Robust Trend with Seasonal Ratio forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days): Blends a Theil-Sen robust trend extrapolation
  with the seasonal ratio forecast at equal weight (0.5 each).
  (a) Trend: Compute Theil-Sen estimator (median of all pairwise slopes) on the
      last min(8, len(df)) observations with x = sequential week index (0-based).
      Extrapolate to target by evaluating at x = (n_selected - 1) + week_offset,
      where week_offset = gap_days / 7.0.
  (b) Seasonal ratio: last_obs * (seasonal_analogue_target / seasonal_analogue_last),
      falling back to last_obs if seasonal data is unavailable or denominator is zero.
  (c) Final = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast.
  If fewer than 3 observations are available, use seasonal_ratio_forecast directly.

- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.

- Long lag (> 60 days): forecast = seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation from check example: The check example uses 6 observations and x=6 for
the extrapolation point, but the implementation instructions specify n=min(8, len(df))
and x_target = (n-1) + week_offset. With the check's gap of 14 days, week_offset=2.0,
and n=8, x_target=9. We implement the formula as stated in the instructions.
The Theil-Sen estimator provides robustness to outliers in the recent window,
reducing over-extrapolation when a single spike inflates the OLS slope.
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


def theil_sen_slope_intercept(x, y):
    """Compute Theil-Sen slope and intercept.

    slope = median of all pairwise slopes (y_j - y_i) / (x_j - x_i) for i < j
    intercept = median of (y_i - slope * x_i) for i = 0..n-1
    """
    n = len(x)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if dx != 0:
                slopes.append((y[j] - y[i]) / dx)

    if not slopes:
        return 0.0, float(np.median(y))

    slope = float(np.median(slopes))
    intercepts = y - slope * x
    intercept = float(np.median(intercepts))
    return slope, intercept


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

        # Trend extrapolation component using Theil-Sen (requires at least 3 observations)
        n_selected = min(8, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            slope, intercept = theil_sen_slope_intercept(x, y)

            # Week offset from last observation to target
            week_offset = gap_days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = intercept + slope * x_target
        else:
            # Fallback: use seasonal_ratio_forecast directly
            trend_extrapolation = None

        if trend_extrapolation is not None:
            # Blend
            forecast = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast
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
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```