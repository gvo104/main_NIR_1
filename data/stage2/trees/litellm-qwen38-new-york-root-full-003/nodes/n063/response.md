

```python
#!/usr/bin/env python3
"""
Windowed Seasonal Ratio (±14-day mean) for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- For seasonal ratio computation, instead of picking a single closest observation,
  collects all rows whose date falls within [seasonal_date - 14 days, seasonal_date + 14 days]
  and returns their mean. This smooths weekly variation and yields a more moderate ratio.

- seasonal_target_window_mean = mean of admissions where date is in
  [target_end_date - 364d - 14d, target_end_date - 364d + 14d]
- seasonal_last_window_mean = mean of admissions where date is in
  [last_date - 364d - 14d, last_date - 364d + 14d]
- ratio = seasonal_target_window_mean / seasonal_last_window_mean

- Fallback: if either window has zero observations, fall back to the single-point
  method (closest observation within 14 days). If the denominator is zero or None,
  set seasonal_ratio_forecast = last_obs (no ratio applied).

- Short lag (gap <= 21 days): Blends a linear trend extrapolation with the
  seasonal ratio forecast using an R²-adaptive weight.
  (a) Trend: OLS on last min(6, len) observations, extrapolate to target.
  (b) Seasonal ratio: last_obs * ratio (windowed).
  (c) w_trend = clip(R², 0.1, 0.9).
  (d) Final = w_trend * trend + (1 - w_trend) * seasonal_ratio_forecast.

- Medium lag (22-60 days): forecast = mean(last 3) * windowed_ratio,
  falling back to mean(last 3) if seasonal data unavailable or denominator zero.

- Long lag (> 60 days): forecast = seasonal_target_window_mean if available,
  else mean(last 3).

- All forecasts clipped to nonnegative and checked for finiteness.

Deviation note: The parent's R²-adaptive weight is retained as specified in the
direction instructions ("Keep the 0.5/0.5 blend weight (from Direction 1) or the
parent's R²-adaptive weight"). We use the parent's R²-adaptive weight.
"""

import json
import os
import numpy as np
import pandas as pd


def find_seasonal_window_mean(df, seasonal_date, window_days=14):
    """Return the mean of admissions for all rows within [seasonal_date - window_days,
    seasonal_date + window_days]. Returns None if no observations in the window."""
    lower = seasonal_date - pd.Timedelta(days=window_days)
    upper = seasonal_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    subset = df.loc[mask, "admissions"]
    if len(subset) == 0:
        return None
    return float(subset.mean())


def find_seasonal_analogue_single(df, target_date, tolerance_days=14):
    """Fallback: find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def get_seasonal_value(df, seasonal_date, window_days=14):
    """Get seasonal value using windowed mean, falling back to single-point method."""
    val = find_seasonal_window_mean(df, seasonal_date, window_days)
    if val is not None:
        return val
    # Fallback to single-point method
    return find_seasonal_analogue_single(df, seasonal_date, tolerance_days=window_days)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Compute seasonal dates (52 weeks = 364 days)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_last_date = last_date - pd.Timedelta(days=364)

    # Get windowed seasonal values (with single-point fallback)
    seasonal_target_val = get_seasonal_value(df, seasonal_target_date)
    seasonal_last_val = get_seasonal_value(df, seasonal_last_date)

    # Determine if seasonal ratio is usable
    seasonal_usable = (
        seasonal_target_val is not None
        and seasonal_last_val is not None
        and seasonal_last_val > 0
    )

    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])

        # Seasonal ratio component (windowed)
        if seasonal_usable:
            ratio = seasonal_target_val / seasonal_last_val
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

            # Compute R²
            y_pred = a + b * x
            SS_res = np.sum((y - y_pred) ** 2)
            SS_tot = np.sum((y - y_mean) ** 2)
            if SS_tot > 0:
                r_squared = 1.0 - SS_res / SS_tot
            else:
                r_squared = 0.0

            # Adaptive weight: clip R² to [0.1, 0.9]
            w_trend = float(np.clip(r_squared, 0.1, 0.9))

            # Week offset from last observation to target
            week_offset = (target_end_date - last_date).days / 7.0
            x_target = (n_selected - 1) + week_offset
            trend_extrapolation = a + b * x_target
        else:
            w_trend = 0.0
            trend_extrapolation = last_obs

        # Adaptive blend
        forecast = (
            w_trend * trend_extrapolation + (1.0 - w_trend) * seasonal_ratio_forecast
        )

    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_target_val / seasonal_last_val
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean
    else:
        # Long lag: use the windowed seasonal target mean directly
        if seasonal_target_val is not None:
            forecast = seasonal_target_val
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