"""
Phase-Adaptive SWLY/Trend Blend for weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read ./input/history.csv and ./input/task.json; parse dates and keep only rows with date <= issue_date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Compute swly_date = target_end_date - 364 days; find closest history date within 7 days as swly_value.
  4. Compute linear trend from last min(6, n) rows, extrapolated to target_end_date.
  5. If swly_value is None: forecast = trend (or median fallback if history is empty).
  6. If swly_value is available:
     - If lag_days > 60: return swly_value directly (long-lag branch avoids unreliable trend extrapolation).
     - Otherwise (short-lag): use phase-adaptive blend:
       a. Find closest neighbor within 14 days of swly_date (excluding the swly row itself), tie to earliest date.
       b. Estimate last_year_slope from the neighbor and swly_value.
       c. Choose weight: 0.5 for missing/weak slopes, 0.6 for same-sign slopes, 0.4 for opposite signs.
       d. forecast = weight * swly_value + (1 - weight) * trend_forecast.
  7. Clamp to finite nonnegative float and write prediction.json.

Applicability:
  - The same-week-last-year (SWLY) anchor captures the seasonal level well.
  - The short momentum adjustment (trend) helps when the target is near the latest observation
    and the season is in a similar phase to last year.
  - For long-lag origins (lag > 60 days), the trend extrapolation over many weeks is unreliable,
    so the SWLY anchor alone is used.

Deviation from parent:
  - Replaces the parent's primary multiplicative YoY ratio mechanism with the ancestor's
    additive phase-adaptive blend. The parent scored 402.75 MAE while the ancestor scored 233.05.
  - Does not compute or use YoY ratios at all.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_idx(dates, target_date, tol_days=7):
    """Find the index of the closest date to target_date within tol_days.
    Returns None if no date is within tolerance. Ties broken by earliest date."""
    date_diffs = (dates - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff > pd.Timedelta(days=tol_days):
        return None
    # Find all indices within tolerance, pick the one with smallest abs diff, tie to earliest
    mask = date_diffs <= min_diff
    candidates = np.where(mask.values)[0]
    # Among candidates with the same min diff, pick earliest date
    min_dates = dates[candidates]
    earliest = min_dates.min()
    earliest_mask = candidates[(dates[candidates] == earliest)]
    return int(earliest_mask[0])


def compute_trend(history, target_end_date):
    """Compute linear trend forecast from last min(6, n) observations, extrapolated to target_end_date.
    Returns (trend_forecast, slope)."""
    n = len(history)
    if n == 0:
        return 0.0, 0.0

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


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"]).reset_index(
        drop=True
    )
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure output directory exists
    os.makedirs("./working", exist_ok=True)

    # Keep only rows with date <= issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    n = len(history)

    if n == 0:
        forecast = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_obs_date = history["date"].iloc[-1]
    last_obs_value = float(history["admissions"].iloc[-1])
    lag_days = (target_end_date - last_obs_date).days

    # Step 1: Find SWLY value
    swly_date = target_end_date - pd.Timedelta(days=364)
    swly_idx = find_closest_idx(history["date"], swly_date, tol_days=7)

    if swly_idx is not None:
        swly_value = float(history["admissions"].iloc[swly_idx])
    else:
        swly_value = None

    # Step 2: Compute trend forecast
    trend_forecast, this_year_slope = compute_trend(history, target_end_date)

    # Handle NaN/inf in trend
    if not np.isfinite(trend_forecast):
        fallback_n = min(4, n)
        trend_forecast = float(history["admissions"].iloc[-fallback_n:].median())
        if not np.isfinite(trend_forecast):
            trend_forecast = 0.0

    # Step 3: Generate forecast
    if swly_value is None:
        # No SWLY available, use trend
        forecast = trend_forecast
    elif lag_days > 60:
        # Long-lag: use SWLY anchor directly
        forecast = swly_value
    else:
        # Short-lag: phase-adaptive blend
        # Find closest neighbor within 14 days of swly_date, excluding the swly row
        swly_date_ts = target_end_date - pd.Timedelta(days=364)
        date_diffs = (history["date"] - swly_date_ts).abs()
        neighbor_mask = date_diffs <= pd.Timedelta(days=14)
        neighbor_mask.iloc[swly_idx] = False
        neighbors_idx = np.where(neighbor_mask.values)[0]

        last_year_slope = None
        if len(neighbors_idx) >= 1:
            # Find closest neighbor, tie to earliest date
            neighbor_diffs = date_diffs[neighbor_mask]
            min_neighbor_diff = neighbor_diffs.min()
            closest_mask = neighbor_diffs == min_neighbor_diff
            closest_candidates = neighbors_idx[closest_mask.values]
            # Tie to earliest date
            neighbor_dates = history["date"].iloc[closest_candidates]
            earliest_neighbor_date = neighbor_dates.min()
            earliest_mask = closest_candidates[neighbor_dates == earliest_neighbor_date]
            neighbor_idx = int(earliest_mask[0])

            neighbor_date = history["date"].iloc[neighbor_idx]
            neighbor_value = float(history["admissions"].iloc[neighbor_idx])
            weeks_between = abs((neighbor_date - swly_date_ts).days) / 7.0

            if weeks_between > 0:
                if neighbor_date < swly_date_ts:
                    last_year_slope = (swly_value - neighbor_value) / weeks_between
                else:
                    last_year_slope = (neighbor_value - swly_value) / weeks_between

        # Choose weight
        if (
            last_year_slope is None
            or abs(last_year_slope) < 3
            or abs(this_year_slope) < 3
        ):
            swly_weight = 0.5
        elif np.sign(last_year_slope) == np.sign(this_year_slope):
            swly_weight = 0.6
        else:
            swly_weight = 0.4

        forecast = swly_weight * swly_value + (1 - swly_weight) * trend_forecast

    # Step 4: Clamp to finite nonnegative float
    if not np.isfinite(forecast):
        fallback_n = min(4, n)
        forecast = float(history["admissions"].iloc[-fallback_n:].median())
        if not np.isfinite(forecast):
            forecast = 0.0

    forecast = max(0.0, float(forecast))

    # Write output
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
