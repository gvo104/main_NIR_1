

```python
"""
Holt-Seasonal Blend for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), blend Holt's Double Exponential Smoothing
extrapolation with the annual analogue (observation closest to target_end_date - 364 days).
The blend is 0.5 * holt_fc + 0.5 * analogue_val, providing a seasonal anchor that
pure trend extrapolation from a low or high base cannot infer.

For long lags (h > 8), uses the annual analogue alone (same as parent).

Holt's parameters are selected by grid search on (alpha, beta) minimizing
one-step-ahead MAE on the last 20% of history.

Applicability: Best when lag is short (h <= 8) and a same-period-last-year
observation exists within 21 days of the analogue target date. If no such
observation exists, falls back to pure Holt's.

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
        # Long lag: use annual analogue (same as parent)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
        idx = int(np.argmin(date_diffs))
        prediction = max(y[idx], 0.0)

    else:
        # Short lag: blend Holt's with annual analogue
        # Step 1: Grid search Holt's parameters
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

        # Refit on full data and forecast h steps
        holt_fc = holt_forecast_h(y, best_alpha, best_beta, h)

        # Step 2: Compute annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
        idx = int(np.argmin(date_diffs))
        min_diff_days = date_diffs[idx]

        # Step 3: Blend or use pure Holt's
        if min_diff_days > 21.0:
            # No observation close enough to analogue target; use pure Holt's
            prediction = holt_fc
        else:
            # Blend: 0.5 * holt_fc + 0.5 * analogue_val
            analogue_val = y[idx]
            prediction = 0.5 * holt_fc + 0.5 * analogue_val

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