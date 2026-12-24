"""
Multiplicative Seasonal Ratio for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), blend two components:
  1. Multiplicative seasonal ratio (weight 0.6): current_obs * (ly_target_val / ly_current_val),
     where ly_current_val is the observation closest to last_obs_date - 364 days and
     ly_target_val is the observation closest to target_end_date - 364 days (both within 21 days).
  2. Holt's Double Exponential Smoothing (weight 0.4): grid search over alpha and beta
     minimizing one-step-ahead MAE on the last 20% of history, then extrapolate h steps.

  prediction = 0.6 * seasonal_forecast + 0.4 * holt_forecast

Fallbacks:
  - If ly_current_val <= 5 or either LY value is None: fall back to additive delta
    (current_obs + ly_target_val - ly_current_val) if available, else Holt's alone.
  - If n < 4 (insufficient for Holt's): use seasonal_forecast alone.
  - If both fail: use current_obs.

For long lags (h > 8): retain the parent's annual analogue logic unchanged
(closest observation to target_end_date - 364 days within 365 days).

All predictions clipped to max(prediction, 0.0).

Deviation: None from the assigned direction. The multiplicative ratio correctly
scales the expected seasonal acceleration with the current level rather than
adding a fixed absolute increment, which is more appropriate when influenza
admissions grow approximately exponentially during a season.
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


def compute_holt_forecast(y, h):
    """
    Grid search Holt's parameters and return the h-step forecast.
    Returns None if insufficient data (n < 4).
    """
    n = len(y)
    if n < 4:
        return None

    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    betas = [0.01, 0.05, 0.1, 0.3, 0.5]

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

    return holt_forecast_h(y, best_alpha, best_beta, h)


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
        # Long lag: use annual analogue (parent logic unchanged)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        val, _ = find_closest_obs(dates, y, analogue_target, max_days=365.0)
        if val is not None:
            prediction = val
        else:
            prediction = current_obs
        prediction = max(prediction, 0.0)

    else:
        # Short lag: Multiplicative Seasonal Ratio (blend)
        # Compute last-year values
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_val, ly_current_diff = find_closest_obs(
            dates, y, ly_current_target, max_days=21.0
        )

        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_val, ly_target_diff = find_closest_obs(
            dates, y, ly_target_target, max_days=21.0
        )

        # Compute seasonal forecast (multiplicative ratio)
        seasonal_forecast = None
        if ly_current_val is not None and ly_target_val is not None:
            if ly_current_val > 5:
                # Primary: multiplicative ratio
                seasonal_ratio = ly_target_val / ly_current_val
                seasonal_forecast = current_obs * seasonal_ratio
            else:
                # Fallback: additive delta (ly_current_val too small for reliable ratio)
                seasonal_delta = ly_target_val - ly_current_val
                seasonal_forecast = current_obs + seasonal_delta
        elif ly_target_val is not None and ly_current_val is not None:
            # This case is already handled above, but keep for clarity
            seasonal_forecast = current_obs + (ly_target_val - ly_current_val)

        # If both LY values available but ly_current_val <= 5, try additive
        if (
            seasonal_forecast is None
            and ly_current_val is not None
            and ly_target_val is not None
        ):
            seasonal_forecast = current_obs + (ly_target_val - ly_current_val)

        # Compute Holt's forecast
        holt_forecast = compute_holt_forecast(y, h)

        # Blend logic
        if seasonal_forecast is not None and holt_forecast is not None:
            prediction = 0.6 * seasonal_forecast + 0.4 * holt_forecast
        elif seasonal_forecast is not None:
            # Holt's failed (n < 4), use seasonal alone
            prediction = seasonal_forecast
        elif holt_forecast is not None:
            # Seasonal failed (missing LY obs), use Holt's alone
            prediction = holt_forecast
        else:
            # Both failed, use current_obs
            prediction = current_obs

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
