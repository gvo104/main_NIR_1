

```python
"""
Damped Trend Holt's for Short Lag + Phase-matched YoY ratio for Long Lag.

Mechanism:
- For short lags (h <= 8): Fit damped Holt's level+trend model via grid search on
  (alpha, beta, phi) minimizing one-step-ahead MAE on the last 20% of history.
  The damping factor phi < 1 causes the trend to decay over the forecast horizon,
  reducing over-extrapolation during sharp accelerations.
  Damped trend update: T[t] = beta*(L[t]-L[t-1]) + (1-beta)*phi*T[t-1]
  h-step forecast: pred = L + T * phi * (1 - phi^h) / (1 - phi)  [phi != 1]
                   pred = L + h * T                                [phi == 1]
- For long lags (h > 8): Phase-matched annual analogue with YoY ratio (unchanged from parent).

Applicability: When recent values show sharp acceleration (e.g., 15 to 55 in the last
two weeks), undamped Holt's extrapolates the trend linearly, potentially yielding
forecasts well above the last observed value. A damped trend (phi in 0.7-0.95)
produces a forecast between the last value and the undamped extrapolation,
reducing over-prediction risk while still capturing the upward direction.

Deviation: None from the assigned direction.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


def holt_damped_fit(y, alpha, beta, phi):
    """Fit damped Holt's method, return final level and trend."""
    n = len(y)
    if n < 2:
        return y[0], 0.0

    L = np.zeros(n)
    T = np.zeros(n)
    L[0] = y[0]
    T[0] = y[1] - y[0]

    for t in range(1, n):
        L[t] = alpha * y[t] + (1.0 - alpha) * (L[t - 1] + phi * T[t - 1])
        T[t] = beta * (L[t] - L[t - 1]) + (1.0 - beta) * phi * T[t - 1]

    return L[-1], T[-1]


def holt_damped_forecast_h(y, alpha, beta, phi, h):
    """Fit damped Holt's on full series and forecast h steps ahead."""
    L, T = holt_damped_fit(y, alpha, beta, phi)
    if phi == 1.0:
        return L + h * T
    else:
        damping_sum = phi * (1.0 - phi ** h) / (1.0 - phi)
        return L + T * damping_sum


def holt_damped_one_step_ahead_mae(y, alpha, beta, phi, split_idx):
    """
    Fit on y[:split_idx], then generate one-step-ahead forecasts for y[split_idx:].
    Returns MAE.
    """
    train = y[:split_idx]
    val = y[split_idx:]

    if len(train) < 2 or len(val) == 0:
        return np.inf

    L_curr, T_curr = holt_damped_fit(train, alpha, beta, phi)

    errors = []
    for t in range(len(val)):
        fc = L_curr + phi * T_curr
        errors.append(abs(fc - val[t]))
        L_new = alpha * val[t] + (1.0 - alpha) * (L_curr + phi * T_curr)
        T_curr = beta * (L_new - L_curr) + (1.0 - beta) * phi * T_curr
        L_curr = L_new

    return np.mean(errors)


def holt_forecast_h(y, alpha, beta, h):
    """Fit undamped Holt's on full series and forecast h steps ahead (for long-lag fallback)."""
    n = len(y)
    if n < 2:
        return y[0]
    L = np.zeros(n)
    T = np.zeros(n)
    L[0] = y[0]
    T[0] = y[1] - y[0]
    for t in range(1, n):
        L[t] = alpha * y[t] + (1.0 - alpha) * (L[t - 1] + T[t - 1])
        T[t] = beta * (L[t] - L[t - 1]) + (1.0 - beta) * T[t - 1]
    return L[-1] + h * T


def holt_one_step_ahead_mae(y, alpha, beta, split_idx):
    """
    Fit undamped Holt's on y[:split_idx], then generate one-step-ahead forecasts for y[split_idx:].
    Returns MAE.
    """
    train = y[:split_idx]
    val = y[split_idx:]

    if len(train) < 2 or len(val) == 0:
        return np.inf

    n = len(train)
    L = np.zeros(n)
    T = np.zeros(n)
    L[0] = train[0]
    T[0] = train[1] - train[0]
    for t in range(1, n):
        L[t] = alpha * train[t] + (1.0 - alpha) * (L[t - 1] + T[t - 1])
        T[t] = beta * (L[t] - L[t - 1]) + (1.0 - beta) * T[t - 1]

    L_curr, T_curr = L[-1], T[-1]

    errors = []
    for t in range(len(val)):
        fc = L_curr + T_curr
        errors.append(abs(fc - val[t]))
        L_new = alpha * val[t] + (1.0 - alpha) * (L_curr + T_curr)
        T_curr = beta * (L_new - L_curr) + (1.0 - beta) * T_curr
        L_curr = L_new

    return np.mean(errors)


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

    # Compute horizon in weeks
    h = int(round((target_end_date - last_obs_date).days / 7.0))
    h = max(h, 1)

    # Edge case: too few observations
    if len(y) < 4:
        prediction = max(y[-1], 0.0)

    elif h > 8:
        # Long lag: phase-matched annual analogue with YoY ratio (unchanged from parent)
        anchor = target_end_date - pd.Timedelta(days=364)

        # Step 1: seasonal_base from ±14 days of anchor
        window_start = anchor - pd.Timedelta(days=14)
        window_end = anchor + pd.Timedelta(days=14)
        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            seasonal_base = float(np.mean(window_values))
        elif len(window_values) == 1:
            seasonal_base = float(window_values[0])
        else:
            # Fallback: nearest observation to anchor
            date_diffs = np.abs((dates - anchor).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            seasonal_base = float(y[idx])

        # If seasonal_base <= 0, try Holt or last value
        if seasonal_base <= 0:
            alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
            betas = [0.01, 0.05, 0.1, 0.3, 0.5]
            n = len(y)
            split_idx = max(2, min(int(n * 0.8), n - 1))
            best_mae = np.inf
            best_alpha, best_beta = 0.3, 0.1
            for alpha in alphas:
                for beta in betas:
                    mae = holt_one_step_ahead_mae(y, alpha, beta, split_idx)
                    if mae < best_mae:
                        best_mae = mae
                        best_alpha, best_beta = alpha, beta
            holt_pred = holt_forecast_h(y, best_alpha, best_beta, h)
            if np.isfinite(holt_pred) and holt_pred > 0:
                prediction = holt_pred
            else:
                prediction = max(y[-1], 0.0)
        else:
            # Step 2: Phase ratio from ±28 days of anchor
            phase_start = anchor - pd.Timedelta(days=28)
            phase_end = anchor + pd.Timedelta(days=28)
            phase_mask = (dates >= phase_start) & (dates <= phase_end)
            phase_indices = np.where(phase_mask)[0]

            ratios = []
            for i in phase_indices:
                x = y[i]
                if x <= 0:
                    continue
                # Find d - 364 within ±3 days in full history
                shifted_date = dates[i] - pd.Timedelta(days=364)
                date_diffs = np.abs((dates - shifted_date).total_seconds()) / 86400.0
                min_diff = np.min(date_diffs)
                if min_diff <= 3.0:
                    idx_match = int(np.argmin(date_diffs))
                    z = y[idx_match]
                    if z > 0:
                        ratios.append(x / z)

            if len(ratios) >= 3:
                raw = float(np.median(ratios))
                confidence = min(1.0, len(ratios) / 4.0)
                ratio = 1.0 + (raw - 1.0) * confidence
                ratio = max(0.5, min(2.0, ratio))
            else:
                ratio = 1.0

            prediction = seasonal_base * ratio
            prediction = max(prediction, 0.0)

    else:
        # Short lag: grid search damped Holt's parameters (alpha, beta, phi)
        alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
        betas = [0.01, 0.05, 0.1, 0.3, 0.5]
        phis = [0.7, 0.8, 0.9, 0.95, 1.0]

        n = len(y)
        split_idx = int(n * 0.8)
        split_idx = max(split_idx, 2)
        split_idx = min(split_idx, n - 1)

        best_mae = np.inf
        best_alpha, best_beta, best_phi = 0.3, 0.1, 1.0

        for alpha in alphas:
            for beta in betas:
                for phi in phis:
                    mae = holt_damped_one_step_ahead_mae(y, alpha, beta, phi, split_idx)
                    if mae < best_mae:
                        best_mae = mae
                        best_alpha, best_beta, best_phi = alpha, beta, phi

        prediction = holt_damped_forecast_h(y, best_alpha, best_beta, best_phi, h)
        prediction = max(prediction, 0.0)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = max(y[-1], 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```