"""
Holt's linear trend method blended with seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Fit Holt's linear trend method on the full admissions series (sorted by date).
     Initialize level_0 = y[0], trend_0 = y[1] - y[0].
     For t=1..T-1:
       level_t = alpha*y[t] + (1-alpha)*(level_{t-1} + trend_{t-1})
       trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
     Use alpha=0.3, beta=0.1.
  4. For short-lag (lag_days <= 28):
     h = lag_days / 7
     trend_forecast = level_T + h * trend_T, clipped to >= 0.
     Compute CV of last 4 values; if CV > 0.5, alpha_blend=0.5 else 0.8.
     forecast = alpha_blend * trend_forecast + (1-alpha_blend) * seasonal_analogue.
  5. For long-lag (lag_days > 28):
     damped_level = level_T (trend attenuated over long horizon).
     forecast = 0.2 * damped_level + 0.8 * seasonal_analogue.
  6. Seasonal analogue: row closest to target_end_date - 364 days.
     If gap > 21 days, use pure trend_forecast or damped_level respectively.
  7. Fallback: if len(df) < 3, use pure persistence (last_obs_val).
  8. Clip to [0, inf), write to ./working/prediction.json.

Deviation from plan: None material. The plan's formula "h = lag_days/7" is used directly
as the number of weeks to extrapolate beyond the last fitted observation. The Holt's
method processes the full history so that a single spike (e.g., 347) only partially
enters the trend component, producing a more conservative extrapolation than OLS on
the last 4 points.
"""

import json
import os
import numpy as np
import pandas as pd


def holt_linear_trend(y, alpha=0.3, beta=0.1):
    """Fit Holt's linear trend method. Returns (final_level, final_trend)."""
    n = len(y)
    if n < 2:
        return float(y[0]), 0.0

    level = float(y[0])
    trend = float(y[1] - y[0])

    for t in range(1, n):
        prev_level = level
        level = alpha * y[t] + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend

    return level, trend


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: no rows
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal analogue: row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Determine forecast based on lag and data availability
    if len(df) < 3:
        # Fallback: fewer than 3 observations, use pure persistence
        forecast = last_obs_val
    elif lag_days <= 28:
        # Short-lag: Holt's trend extrapolation
        y = df["admissions"].values.astype(float)
        level_T, trend_T = holt_linear_trend(y, alpha=0.3, beta=0.1)

        h = lag_days / 7.0
        trend_forecast = level_T + h * trend_T
        if trend_forecast < 0:
            trend_forecast = 0.0

        # Compute CV of last 4 values for alpha_blend
        n_vals = min(4, len(df))
        recent_values = y[-n_vals:]
        mean_val = np.mean(recent_values)
        if mean_val > 0:
            cv = np.std(recent_values) / mean_val
            if cv > 0.5:
                alpha_blend = 0.5
            else:
                alpha_blend = 0.8
        else:
            alpha_blend = 0.8

        # Blend with seasonal analogue
        if seasonal_gap > 21:
            forecast = trend_forecast
        else:
            forecast = (
                alpha_blend * trend_forecast
                + (1.0 - alpha_blend) * seasonal_analogue_val
            )
    else:
        # Long-lag: damped level with seasonal blend
        y = df["admissions"].values.astype(float)
        level_T, trend_T = holt_linear_trend(y, alpha=0.3, beta=0.1)
        damped_level = level_T

        if seasonal_gap > 21:
            forecast = damped_level
        else:
            forecast = 0.2 * damped_level + 0.8 * seasonal_analogue_val

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
