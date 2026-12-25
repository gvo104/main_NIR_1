

```python
"""
Triangular-Weighted Seasonal Window for Long Lag + Holt's Double Exponential Smoothing for Short Lag.

Mechanism:
- For short lags (h <= 8): Fit Holt's level+trend model via grid search on (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history. Forecast h steps ahead.
- For long lags (h > 8):
  1. anchor = target_end_date - 364 days (the annual analogue).
  2. seasonal_base = triangular-weighted mean of observations within ±28 days of anchor.
     Weight for observation at date d: w = 1.0 - abs((d - anchor).days) / 28.0
     seasonal_base = sum(w_i * x_i) / sum(w_i) for all observations with w_i > 0.
     Fallback: nearest single observation to anchor; if none or <= 0, use Holt forecast h steps
     clamped nonnegative, or max(y[-1], 0) if unavailable.
  3. Phase ratio: restrict evidence to observations within ±28 days of anchor.
     For each such observation d with value x > 0, find d - 364 days within ±3 days
     in history with value z > 0. If found, record ratio x/z.
  4. If >= 3 valid ratios: raw = median(ratios), confidence = min(1, count/4),
     ratio = 1 + (raw - 1) * confidence, capped to [0.5, 2.0].
     Otherwise ratio = 1.
  5. prediction = max(0, seasonal_base * ratio).

Applicability: The parent used a uniform mean over ±14 days of the anchor for the seasonal base.
This widens the window to ±28 days with triangular weights (peak=1 at anchor, linearly decreasing
to 0 at edges), incorporating more observations while keeping the anchor most influential.
This reduces variance in the seasonal base estimate, particularly for the 7 long-lag origins
(161-203 day gaps) where the seasonal base is a single dominant component of the forecast.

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
        # Long lag: phase-matched annual analogue with YoY ratio
        anchor = target_end_date - pd.Timedelta(days=364)

        # Step 1: seasonal_base from triangular-weighted mean over ±28 days of anchor
        window_start = anchor - pd.Timedelta(days=28)
        window_end = anchor + pd.Timedelta(days=28)
        mask = (dates >= window_start) & (dates <= window_end)
        window_dates = dates[mask]
        window_values = y[mask]

        if len(window_values) > 0:
            # Compute triangular weights: peak=1 at anchor, linearly decreasing to 0 at edges
            day_diffs = np.abs((window_dates - anchor).total_seconds()) / 86400.0
            weights = 1.0 - day_diffs / 28.0
            # Only use observations with positive weight
            pos_mask = weights > 0
            if pos_mask.sum() > 0:
                w = weights[pos_mask]
                v = window_values[pos_mask]
                seasonal_base = float(np.sum(w * v) / np.sum(w))
            else:
                # All weights are zero (boundary case), fall back to nearest
                date_diffs_all = np.abs((dates - anchor).total_seconds()) / 86400.0
                idx = int(np.argmin(date_diffs_all))
                seasonal_base = float(y[idx])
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
            # Step 2: Phase ratio from ±28 days of anchor (unchanged from parent)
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