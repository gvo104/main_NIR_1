#!/usr/bin/env python3
"""
Seasonal Ratio Scaling: one-week-ahead forecasting of weekly Illinois influenza
hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag):
  1. Find seasonal_target: observation in df closest to (target_end_date - 364 days) within ±14 days.
  2. Find seasonal_current: observation in df closest to (last_obs_date - 364 days) within ±14 days.
  3. If both found and seasonal_current > 0:
     ratio = last_obs_value / seasonal_current, clamped to [0.3, 3.0]
     Forecast = ratio * seasonal_target
  4. If either not found or seasonal_current == 0:
     Fall back to linear trend + seasonal blend (fit linear trend on last min(6,n) obs,
     find seasonal_target, forecast = 0.6*max(0,trend) + 0.4*seasonal_target;
     if no seasonal_target, use trend alone).
- If lag_days > 28 (long-lag): use annual analogue (closest obs to target_end_date - 364 days
  within ±7, else ±14, else same-month prior year median, else overall median).
- Fallbacks: len(df)==0 → 0; len(df)==1 → that value.
- All forecasts clamped to max(0, value).

This approach captures the relative intensity of the current season vs. last year
at the same calendar position, naturally scaling with seasonal strength without
the fixed-weight assumption of additive blending.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_seasonal_anchor(df, anchor_date, max_days=14):
    """Find the observation value closest to anchor_date within max_days.
    Returns None if no observation is within the window."""
    date_diffs = (df["date"] - anchor_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def _linear_trend_blend(df, target_end_date):
    """Linear trend + seasonal blend fallback for short-lag cases."""
    n = min(6, len(df))
    window = df.iloc[-n:].reset_index(drop=True)
    y = window["admissions"].values.astype(float)
    first_date = window.iloc[0]["date"]
    x = np.arange(n, dtype=float)

    try:
        coeffs = np.polyfit(x, y, 1)
        slope, intercept = coeffs
        x_target = (target_end_date - first_date).days / 7.0
        trend = slope * x_target + intercept
        trend = max(0.0, float(trend))
    except Exception:
        trend = max(0.0, float(df.iloc[-1]["admissions"]))

    # Find seasonal analogue
    anchor = target_end_date - pd.Timedelta(days=364)
    seasonal = _find_seasonal_anchor(df, anchor, max_days=14)

    if seasonal is not None:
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

    # Try ±14 days
    mask_14 = date_diffs <= pd.Timedelta(days=14)
    if mask_14.any():
        candidates = df[mask_14]
        closest_idx = (candidates["date"] - anchor).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Fallback: median of observations in the same month of the prior year
    target_month = target_end_date.month
    prior_year = target_end_date.year - 1

    month_mask = (df["date"].dt.month == target_month) & (
        df["date"].dt.year == prior_year
    )
    if month_mask.any():
        return float(df.loc[month_mask, "admissions"].median())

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
        last_obs_value = float(df.iloc[-1]["admissions"])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: Seasonal Ratio Scaling
            # Step 1: Find seasonal_target (last year's value at target position)
            anchor_target = target_end_date - pd.Timedelta(days=364)
            seasonal_target = _find_seasonal_anchor(df, anchor_target, max_days=14)

            # Step 2: Find seasonal_current (last year's value at current position)
            anchor_current = last_obs_date - pd.Timedelta(days=364)
            seasonal_current = _find_seasonal_anchor(df, anchor_current, max_days=14)

            # Step 3: If both found and seasonal_current > 0, use ratio scaling
            if (
                seasonal_target is not None
                and seasonal_current is not None
                and seasonal_current > 0
            ):
                ratio = last_obs_value / seasonal_current
                ratio = max(0.3, min(3.0, ratio))
                forecast = ratio * seasonal_target
                forecast = max(0.0, float(forecast))
            else:
                # Step 4: Fall back to linear trend + seasonal blend
                forecast = _linear_trend_blend(df, target_end_date)
        else:
            # Long-lag: annual analogue
            forecast = _long_lag_forecast(df, target_end_date)
            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
