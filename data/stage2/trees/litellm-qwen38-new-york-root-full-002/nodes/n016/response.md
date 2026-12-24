

```python
"""
Year-over-Year Ratio Scaling for Long Lag + Holt's Double Exponential Smoothing for Short Lag.

Mechanism:
- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history. Forecast h steps ahead.
- For long lags (h > 8):
  1. Compute the annual analogue date (target_end_date - 364 days).
  2. Find all observations within ±14 days of that analogue date; seasonal_base = their mean
     (fallback: single closest observation if <2 found).
  3. Compute year-over-year ratio: for each observation in the last 30 weeks of history,
     check if its date minus 364 days matches an observation in history (within ±3 days).
     If so and the last-year value > 0, record ratio = current / last_year.
     season_ratio = median of valid ratios (or 1.0 if fewer than 4 valid ratios).
  4. prediction = seasonal_base * season_ratio, clamped to nonnegative.

Applicability: The 2023-24 flu season is measurably stronger than 2022-23 in the overlap
period (e.g., 163 vs 37 in late April). Scaling the annual analogue by the median
year-over-year ratio calibrates long-lag forecasts to the current season's intensity,
reducing systematic under- or over-prediction on the 7 long-lag origins (161-203 day gaps).

Deviation: None from the assigned direction. The parent's multi-week seasonal window is
preserved as the base, and the YoY ratio scaling is applied on top.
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

    L_curr, T_curr = holt_fit(train, alpha, beta)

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
        # Long lag: annual analogue with YoY ratio scaling
        analogue_target = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_target - pd.Timedelta(days=14)
        window_end = analogue_target + pd.Timedelta(days=14)

        # Find all observations within the ±14 day window
        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 2:
            seasonal_base = float(np.mean(window_values))
        elif len(window_values) == 1:
            seasonal_base = float(window_values[0])
        else:
            # Fallback: find the single closest observation to analogue_target
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            seasonal_base = float(y[idx])

        # Fallback: if seasonal_base is 0 or no observations in window, use last observed value
        if seasonal_base <= 0:
            prediction = max(y[-1], 0.0)
        else:
            # Compute year-over-year ratio from last 30 weeks
            n = len(y)
            last_30_start = max(0, n - 30)
            recent_dates = dates[last_30_start:]
            recent_values = y[last_30_start:]

            ratios = []
            for i in range(len(recent_dates)):
                shifted_date = recent_dates[i] - pd.Timedelta(days=364)
                # Find matching observation within ±3 days in full history
                date_diffs = np.abs((dates - shifted_date).total_seconds()) / 86400.0
                min_diff = np.min(date_diffs)
                if min_diff <= 3.0:
                    idx_match = int(np.argmin(date_diffs))
                    last_year_value = y[idx_match]
                    if last_year_value > 0:
                        ratios.append(recent_values[i] / last_year_value)

            if len(ratios) >= 4:
                season_ratio = float(np.median(ratios))
            else:
                season_ratio = 1.0

            prediction = seasonal_base * season_ratio
            prediction = max(prediction, 0.0)

    else:
        # Short lag: grid search Holt's parameters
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
        prediction = max(y[-1], 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```