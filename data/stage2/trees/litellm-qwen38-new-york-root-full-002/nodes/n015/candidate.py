"""
Additive Seasonal Delta for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), compute the seasonal change observed last year
between the same relative positions (LY_target - LY_current) and add it to the
current observation. This preserves the recent level while incorporating the
expected seasonal acceleration. Unlike the ratio method, this is robust when the
current level is low but the absolute seasonal increase is similar year-over-year.

For long lags (h > 8), uses the annual analogue (closest observation to
target_end_date - 364 days).

Fallback: If either last-year observation is not found within 21 days of the
target date, falls back to Holt's Double Exponential Smoothing with grid search
on (alpha, beta) minimizing one-step-ahead MAE on the last 20% of history.

Applicability: Best when lag is short (h <= 8) and same-period-last-year
observations exist within 21 days of both the current and target analogue dates.

Deviation: None from the assigned direction.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def holt_fit(y, alpha, beta):
    """Fit Holt's method, return final level and trend."""
    n = len(y)
    if n < 2:
        return y[0], 0.0

    L = np.zeros(n)
    T = np.zeros(n)
    L[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        L[t] = alpha * y[t] + (1.0 - alpha) * (L[t - 1] + T[t - 1])
        T[t] = beta * (L[t] - L[t - 1]) + (1.0 - beta) * T[t - 1]

    return L[-1], T[-1]


def holt_forecast_h(y, alpha, beta, h):
    """Fit Holt's on full series and forecast h steps ahead."""
    L, T = holt_fit(y, alpha, beta)
    return L + h * T


def holt_one_step_ahead_mae(y, alpha, beta, split_idx):
    """
    Fit on y[:split_idx], then generate one-step-ahead forecasts for y[split_idx:].
    Returns MAE.
    """
    train = y[:split_idx]
    val = y[split_idx:]

    if len(train) < 2 or len(val) == 0:
        return np.inf

    # Fit on training
    L_curr, T_curr = holt_fit(train, alpha, beta)

    # One-step-ahead forecasts over validation
    errors = []
    for t in range(len(val)):
        fc = L_curr + T_curr
        errors.append(abs(fc - val[t]))
        # Update with actual value
        L_new = alpha * val[t] + (1.0 - alpha) * (L_curr + T_curr)
        T_curr = beta * (L_new - L_curr) + (1.0 - beta) * T_curr
        L_curr = L_new

    return np.mean(errors)


def find_closest_obs(dates, y, target_date, max_days=21.0):
    """
    Find the observation closest to target_date within max_days.
    Returns (value, days_diff) or (None, None) if not found within max_days.
    """
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    idx = int(np.argmin(date_diffs))
    min_diff = date_diffs[idx]
    if min_diff <= max_days:
        return y[idx], min_diff
    return None, None


def main():
    # Read inputs
    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    y = history["admissions"].values.astype(float)
    dates = pd.DatetimeIndex(history["date"].values)
    last_obs_date = dates[-1]
    current_obs = y[-1]

    # Compute horizon in weeks
    h = int(round((target_end_date - last_obs_date).days / 7.0))
    h = max(h, 1)

    # Edge case: too few observations
    if len(y) < 4:
        prediction = max(current_obs, 0.0)

    elif h > 8:
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        val, _ = find_closest_obs(dates, y, analogue_target, max_days=365.0)
        if val is not None:
            prediction = val
        else:
            prediction = current_obs
        prediction = max(prediction, 0.0)

    else:
        # Short lag: Additive Seasonal Delta
        # Find LY_current: observation closest to last_obs_date - 364 days
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_val, ly_current_diff = find_closest_obs(
            dates, y, ly_current_target, max_days=21.0
        )

        # Find LY_target: observation closest to target_end_date - 364 days
        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_val, ly_target_diff = find_closest_obs(
            dates, y, ly_target_target, max_days=21.0
        )

        if ly_current_val is not None and ly_target_val is not None:
            # Additive seasonal delta
            seasonal_delta = ly_target_val - ly_current_val
            prediction = current_obs + seasonal_delta
        else:
            # Fallback: Holt's DEX with grid search
            alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
            betas = [0.01, 0.05, 0.1, 0.3, 0.5]

            n = len(y)
            split_idx = int(n * 0.8)
            split_idx = max(split_idx, 2)
            split_idx = min(split_idx, n - 1)

            best_mae = np.inf
            best_alpha, best_beta = 0.3, 0.1

            for alpha in alphas:
                for beta in betas:
                    mae = holt_one_step_ahead_mae(y, alpha, beta, split_idx)
                    if mae < best_mae:
                        best_mae = mae
                        best_alpha, best_beta = alpha, beta

            prediction = holt_forecast_h(y, best_alpha, best_beta, h)

        prediction = max(prediction, 0.0)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = max(current_obs, 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
