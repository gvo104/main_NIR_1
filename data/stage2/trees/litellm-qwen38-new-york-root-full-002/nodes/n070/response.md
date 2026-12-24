

```python
"""
Pure Holt for short lag + unscaled seasonal window for long lag.

Mechanism:
- For short lags (h <= 8):
  Fit Holt's double exponential smoothing via grid search over
  alphas=[0.1,0.3,0.5,0.7,0.9], betas=[0.01,0.05,0.1,0.3,0.5],
  minimizing one-step-ahead MAE on the last 20% of history (split at
  index max(2, int(0.8*n))). Forecast h steps: L + h*T. Clip to max(0, fc).
  No seasonal blend.

- For long lags (h > 8):
  Compute anchor = target_end_date - 364 days. Find all observations with
  dates in [anchor-14d, anchor+14d]. If >= 1 found: seasonal_base = mean of
  those values. Else: seasonal_base = value at nearest date to anchor.
  If seasonal_base <= 0 or no dates at all: prediction = max(y[-1], 0).
  Else: prediction = max(0, seasonal_base). No ratio scaling.

- Fallback for any non-finite or negative result: max(y[-1], 0).

Applicability: The seasonal anchor blend and YoY ratio scaling in the parent
(n034) added noise at 14-day horizons where recent trend dominates, and the
ratio-scaled annual analogue was less reliable than the unscaled version.
This direction removes both to approach the performance of n002 (pure Holt,
MAE 286.96) and n007 (Holt + unscaled multi-week window, MAE 289.14).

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

    elif h <= 8:
        # Short lag: Pure Holt forecast (no seasonal blend)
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

    else:
        # Long lag: Unscaled seasonal window (no ratio scaling)
        anchor = target_end_date - pd.Timedelta(days=364)
        window_start = anchor - pd.Timedelta(days=14)
        window_end = anchor + pd.Timedelta(days=14)

        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 1:
            seasonal_base = float(np.mean(window_values))
        else:
            # Fallback: nearest single observation
            if len(dates) == 0:
                prediction = max(y[-1], 0.0)
            else:
                date_diffs = np.abs((dates - anchor).total_seconds()) / 86400.0
                idx = int(np.argmin(date_diffs))
                seasonal_base = float(y[idx])

        if seasonal_base <= 0:
            prediction = max(y[-1], 0.0)
        else:
            prediction = max(0.0, seasonal_base)

    # Safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = max(y[-1], 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```