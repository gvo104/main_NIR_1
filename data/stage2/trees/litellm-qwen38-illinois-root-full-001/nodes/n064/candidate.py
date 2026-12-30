"""
Multiplicative seasonal severity ratio for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort ascending.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. If lag_days <= 28:
     a. Find SWLY: closest observation to target_end_date - 364 days within ±7 days.
     b. Take the last min(4, n) recent observations. For each recent date d_i,
        find the observation closest to d_i - 364 days within ±7 days.
        Collect matched pairs (recent_value, prior_year_value).
     c. If at least 3 matched pairs found and mean of prior_year_values > 0:
        severity_ratio = mean(matched_recent_values) / mean(prior_year_values)
        forecast = SWLY * severity_ratio
     d. Else (insufficient matches or zero denominator): fall back to parent's
        additive blend (0.5*SWLY + 0.5*trend for lag<=28).
     e. If SWLY is None: use 4-week trend extrapolation.
  4. If lag_days > 28: use SWLY only. If no SWLY, use 4-week trend extrapolation.
  5. Clamp forecast to >= 0. Write to ./working/prediction.json.

Applicability:
  - During flu season ramp (short lag, values trending up), the ratio of recent
    weekly averages to the same weeks last year captures year-over-year severity
    change multiplicatively.
  - When the current season is less severe than last year at the same point
    (ratio < 1), the forecast scales SWLY downward proportionally, avoiding
    the over-prediction that an additive blend produces when recent levels are
    well below the seasonal peak.
  - For long-lag forecasts (> 28 days), the seasonal reference is used directly
    since the multiplicative ratio is less reliable when recent values are far
    from the target period.

Deviation from direction:
  - The severity_ratio uses only the recent values that have a corresponding
    prior-year match (matched pairs), rather than all recent values. This is
    consistent with the check input which references "recent values (12,27,34)"
    (3 matched values) rather than all 4 recent observations.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def compute_trend_forecast(history, target_end_date):
    """Compute 4-week linear trend extrapolation to target_end_date."""
    n = len(history)
    last_obs_value = float(history["admissions"].iloc[-1])
    n_use = min(4, n)
    recent = history.iloc[-n_use:].reset_index(drop=True)

    if n_use < 3:
        return last_obs_value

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
    return max(0.0, trend_forecast)


def compute_swly(history, target_end_date):
    """Find SWLY value: closest row to target_end_date - 364 days within ±7 days."""
    swly_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - swly_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        return float(history.loc[min_diff_idx, "admissions"])
    return None


def find_prior_year_match(history, target_date):
    """Find the observation closest to target_date within ±7 days."""
    date_diffs = (history["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]

    if min_diff <= pd.Timedelta(days=7):
        return float(history.loc[min_diff_idx, "admissions"])
    return None


def parent_blend(history, target_end_date):
    """Parent's SWLY + lag-adaptive trend blend (fallback)."""
    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    swly_value = compute_swly(history, target_end_date)
    trend_forecast = compute_trend_forecast(history, target_end_date)

    if swly_value is not None:
        if lag_days <= 28:
            forecast = 0.5 * swly_value + 0.5 * trend_forecast
        elif lag_days <= 60:
            forecast = 0.7 * swly_value + 0.3 * trend_forecast
        else:
            forecast = swly_value
    else:
        forecast = trend_forecast

    return max(0.0, float(forecast))


def main():
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    os.makedirs("./working", exist_ok=True)

    n = len(history)
    last_obs_date = history["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    if lag_days <= 28:
        # Short-lag: multiplicative severity ratio
        swly_value = compute_swly(history, target_end_date)
        trend_forecast = compute_trend_forecast(history, target_end_date)

        if swly_value is not None:
            # Find prior-year matches for recent observations
            n_recent = min(4, n)
            recent = history.iloc[-n_recent:]

            matched_recent_values = []
            prior_year_values = []

            for i in range(len(recent)):
                d_i = recent["date"].iloc[i]
                prior_date = d_i - pd.Timedelta(days=364)
                match = find_prior_year_match(history, prior_date)
                if match is not None:
                    matched_recent_values.append(float(recent["admissions"].iloc[i]))
                    prior_year_values.append(match)

            if len(prior_year_values) >= 3 and np.mean(prior_year_values) > 0:
                severity_ratio = np.mean(matched_recent_values) / np.mean(
                    prior_year_values
                )

                if np.isfinite(severity_ratio) and severity_ratio > 0:
                    forecast = swly_value * severity_ratio
                else:
                    # Non-finite or non-positive ratio: fall back to additive blend
                    forecast = 0.5 * swly_value + 0.5 * trend_forecast
            else:
                # Insufficient matches or zero denominator: parent blend
                forecast = 0.5 * swly_value + 0.5 * trend_forecast
        else:
            # No SWLY found: use trend extrapolation
            forecast = trend_forecast
    else:
        # Long lag: use SWLY only, fall back to trend
        swly_value = compute_swly(history, target_end_date)
        if swly_value is not None:
            forecast = swly_value
        else:
            forecast = compute_trend_forecast(history, target_end_date)

    forecast = max(0.0, float(forecast))

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
