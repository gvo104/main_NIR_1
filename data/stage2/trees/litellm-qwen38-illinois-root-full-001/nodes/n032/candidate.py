"""
Multiplicative Seasonal Ratio (YoY Scaling) for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Compute swly_date = target_end_date - 364 days (one year in weeks).
  2. Find the closest history row within ±7 days of swly_date as swly_value.
  3. For each of the last 3 observations in history, compute its SWLY counterpart (date - 364 days)
     and find the closest history row within ±7 days.
  4. For each pair where both values exist and last_year_value > 0, compute ratio = this_year_value / last_year_value.
  5. If at least 1 valid ratio exists: avg_ratio = mean(ratios). forecast = swly_value * avg_ratio.
  6. If no valid ratios (all last_year values are 0 or missing):
     - Short-lag (lag <= 60): fall back to parent's phase-adaptive additive blend.
     - Long-lag (lag > 60): use swly_value directly.
  7. If swly_value is None, use trend forecast.
  8. Clamp forecast to >= 0.

Applicability:
  - In short-lag origins where both this year's and last year's seasons are in the same phase,
    the multiplicative ratio directly captures the relative intensity (e.g., this year running at
    63% of last year's level).
  - This should outperform additive blending when the season tracks last year's shape at a different amplitude.

Deviation from parent:
  - Replaces the phase-adaptive additive blend with a multiplicative YoY ratio approach as the primary mechanism.
  - Retains the parent's trend fallback and phase-adaptive blend as secondary fallbacks.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_idx(history, target_date, tol_days=7):
    """Find the index label of the closest row in history to target_date within tol_days.
    Returns None if no row is within tolerance."""
    date_diffs = (history["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return min_diff_idx
    return None


def compute_trend(history, target_end_date):
    """Compute linear trend forecast from last min(6, n) observations, extrapolated to target_end_date."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(6, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return max(0.0, last_obs_value), 0.0

    y = recent["admissions"].values.astype(float)
    x = np.arange(n_use, dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y - y_mean))

    if Sxx == 0:
        b = 0.0
        a = y_mean
    else:
        b = Sxy / Sxx
        a = y_mean - b * x_mean

    weeks_ahead = (target_end_date - recent["date"].iloc[-1]).days / 7.0
    trend_forecast = a + b * (n_use - 1 + weeks_ahead)
    trend_forecast = max(0.0, trend_forecast)
    return trend_forecast, b


def phase_adaptive_blend(
    history, target_end_date, swly_value, swly_idx, trend_forecast, this_year_slope
):
    """Parent's phase-adaptive additive blend as fallback when no valid YoY ratios exist."""
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days > 60:
        return swly_value

    last_year_slope = None
    swly_date = target_end_date - pd.Timedelta(days=364)
    neighbor_mask = (history["date"] - swly_date).abs() <= pd.Timedelta(days=14)
    neighbor_mask.loc[swly_idx] = False
    neighbors = history[neighbor_mask]

    if len(neighbors) >= 1:
        neighbor_date_diffs = (neighbors["date"] - swly_date).abs()
        closest_neighbor_idx = neighbor_date_diffs.idxmin()
        neighbor_date = history.loc[closest_neighbor_idx, "date"]
        neighbor_value = float(history.loc[closest_neighbor_idx, "admissions"])
        weeks_between = abs((neighbor_date - swly_date).days) / 7.0

        if weeks_between > 0:
            if neighbor_date < swly_date:
                last_year_slope = (swly_value - neighbor_value) / weeks_between
            else:
                last_year_slope = (neighbor_value - swly_value) / weeks_between

    if last_year_slope is None or abs(last_year_slope) < 3 or abs(this_year_slope) < 3:
        swly_weight = 0.5
    elif np.sign(last_year_slope) == np.sign(this_year_slope):
        swly_weight = 0.6
    else:
        swly_weight = 0.4

    return swly_weight * swly_value + (1 - swly_weight) * trend_forecast


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"]).reset_index(
        drop=True
    )
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest_idx(history, swly_date, tol_days=7)

    if swly_idx is not None:
        swly_value = float(history.loc[swly_idx, "admissions"])
    else:
        swly_value = None

    # Step 2: Compute trend forecast
    trend_forecast, this_year_slope = compute_trend(history, target_end_date)

    # Step 3: Compute YoY ratios from last 3 observations
    ratios = []
    if swly_value is not None:
        last_3 = history.iloc[-3:]
        for idx in last_3.index:
            obs_date = history.loc[idx, "date"]
            obs_value = float(history.loc[idx, "admissions"])
            counterpart_date = obs_date - pd.Timedelta(days=364)
            counterpart_idx = find_closest_idx(history, counterpart_date, tol_days=7)
            if counterpart_idx is not None:
                last_year_value = float(history.loc[counterpart_idx, "admissions"])
                if last_year_value > 0:
                    ratio = obs_value / last_year_value
                    ratios.append(ratio)

    # Step 4: Generate forecast
    lag_days = (target_end_date - last_obs_date).days

    if swly_value is None:
        # No SWLY available, use trend
        forecast = trend_forecast
    elif len(ratios) >= 1:
        # Valid ratios exist, use multiplicative YoY scaling
        avg_ratio = float(np.mean(ratios))
        forecast = swly_value * avg_ratio
    else:
        # No valid ratios, fall back
        if lag_days > 60:
            forecast = swly_value
        else:
            forecast = phase_adaptive_blend(
                history,
                target_end_date,
                swly_value,
                swly_idx,
                trend_forecast,
                this_year_slope,
            )

    # Step 5: Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
