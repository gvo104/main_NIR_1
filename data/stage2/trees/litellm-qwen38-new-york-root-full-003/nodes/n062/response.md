

```python
#!/usr/bin/env python3
"""
Fixed 50/50 Trend-Seasonal Blend Weight for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Finds seasonal analogues: the admissions value at the date closest to
  (target_end_date - 364 days) and (last_date - 364 days), requiring the
  closest match to be within 14 days of the target seasonal date.

- Short lag (gap <= 21 days): Blends a linear trend extrapolation with the
  seasonal ratio forecast using a FIXED weight of 0.5 for the trend component.
  (a) Trend: Fit OLS linear regression to the last min(6, len(df)) observations
      with x = sequential week index (0-based). Extrapolate to target by
      evaluating at x = (n_selected - 1) + week_offset, where week_offset is
      the number of weeks from last observation to target_end_date.
  (b) Seasonal ratio: last_obs * (seasonal_analogue_target / seasonal_analogue_last),
      falling back to last_obs if seasonal data is unavailable or denominator is zero.
  (c) Fixed weight: w_trend = 0.5.
  (d) Final = 0.5 * trend_extrapolation + 0.5 * seasonal_ratio_forecast.
  If fewer than 3 observations are available, set w_trend=0 and use seasonal_ratio_forecast.

- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.

- Long lag (> 60 days): forecast = seasonal_analogue_target if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation from parent (n030): The parent used w_trend = clip(R², 0.1, 0.9),
which over-allocates to trend when a single large recent jump inflates R²
(e.g., last week 55 vs prior weeks 0-15 gives R²≈0.94, clipped to 0.9).
The fixed 0.5 weight provides a more stable blend, as validated by n014
(MAE 283.30) outperforming n030 (MAE 329.88).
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

        # Trend extrapolation component (requires at least 3 observations)
        n_selected = min(6, len(df))
        if n_selected >= 3:
            recent = df["admissions"].iloc[-n_selected:].values.astype(float)
            x = np.arange(n_selected, dtype=float)
            y = recent

            # OLS linear regression: y = a + b*x
            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx > 0:
                b = Sxy / Sxx
                a = y_mean - b * x_mean
            else:
                b = 0.0
                a = y_mean

            # Week offset from last observation to target
            week_offset = (target_end_date - last_date).days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = a + b * x_target

            # Fixed weight: 0.5 for trend, 0.5 for seasonal
            w_trend = 0.5
        else:
            # Fallback: not enough data for trend, use seasonal ratio directly
            w_trend = 0.0
            trend_extrapolation = last_obs

        # Fixed 50/50 blend
        forecast = (
            w_trend * trend_extrapolation + (1.0 - w_trend) * seasonal_ratio_forecast
        )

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