#!/usr/bin/env python3
"""
Multi-week robust seasonal ratio for weekly California influenza hospital
admissions forecasting.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, compute two estimates
and blend them with weights 0.3 (damped trend) and 0.7 (seasonal ratio):

(a) Damped linear trend: OLS on last min(6, n) observations with damping
    factor phi=0.7, extrapolated h = gap_days/7 weekly steps.

(b) Multi-week seasonal ratio: Take the last w=min(3, n) weeks. For each,
    compute its 364-day-prior date. Find the observation closest to each
    prior date within 14 days. Let current_mean = mean of the last w
    admissions, prior_mean = mean of the w corresponding last-year
    admissions. If prior_mean > 0, ratio = current_mean / prior_mean.
    Find target_analogue = observation closest to (target_end_date - 364d)
    within 14 days. forecast_seasonal = ratio * target_analogue.
    If any prior-date observation is not found or prior_mean <= 0, fall
    back to the single-point ratio (last_obs * target_analogue /
    last_obs_analogue). If that also fails, use damped_trend alone.

(c) Blend: forecast = 0.3 * damped_trend + 0.7 * forecast_seasonal.

Fallback for long-lag (gap > 28 or n < 3): annual analogue within 14d,
else mean of last 4.

Rationale: During the rising phase of flu season, week-to-week variability
is high. Using a 3-week moving average for the seasonal ratio reduces noise
in the ratio estimate compared to a single-point ratio, producing a more
stable scaling factor that should reduce MAE on the short-lag origins.

Deviation from parent: The seasonal ratio component now uses a 3-week
average in both numerator and denominator instead of a single-point ratio.
All other logic (damped trend, blend weights, fallback) is unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_obs(df, target_date, max_days=14):
    """Find the observation closest to target_date within max_days.
    Returns the admissions value or None if not found."""
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def single_point_ratio(df, last_date, target_end_date, y_last):
    """Compute the parent's single-point seasonal ratio forecast.
    Returns None if the required observations are not available."""
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    last_obs_analogue_date = last_date - pd.Timedelta(days=364)

    target_analogue = find_closest_obs(df, target_analogue_date, max_days=14)
    last_obs_analogue = find_closest_obs(df, last_obs_analogue_date, max_days=14)

    if (
        target_analogue is not None
        and last_obs_analogue is not None
        and last_obs_analogue > 0
    ):
        return y_last * (target_analogue / last_obs_analogue)
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure working directory exists
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: blend damped trend with multi-week seasonal ratio

        # (a) Damped linear trend
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            damped_trend = y_last + b * h
        else:
            damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
            damped_trend = y_last + b * damped_sum

        # (b) Multi-week seasonal ratio
        w = min(3, n)
        last_w = df.iloc[-w:]
        current_mean = float(last_w["admissions"].mean())

        prior_values = []
        all_found = True
        for i in range(w):
            obs_date = last_w["date"].iloc[i]
            prior_date = obs_date - pd.Timedelta(days=364)
            prior_val = find_closest_obs(df, prior_date, max_days=14)
            if prior_val is None:
                all_found = False
                break
            prior_values.append(prior_val)

        forecast_seasonal = None

        if all_found and len(prior_values) == w:
            prior_mean = float(np.mean(prior_values))
            if prior_mean > 0:
                ratio = current_mean / prior_mean
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                target_analogue = find_closest_obs(
                    df, target_analogue_date, max_days=14
                )
                if target_analogue is not None:
                    forecast_seasonal = ratio * target_analogue

        # Fallback to single-point ratio if multi-week failed
        if forecast_seasonal is None:
            forecast_seasonal = single_point_ratio(
                df, last_date, target_end_date, y_last
            )

        # Final fallback: use damped trend
        if forecast_seasonal is None:
            forecast_seasonal = damped_trend

        # (c) Blend
        forecast = 0.3 * damped_trend + 0.7 * forecast_seasonal
    else:
        # Fallback: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[idx])
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
