

```python
"""
Pure Holt for short lag + tightly-capped YoY ratio for long lag.

Mechanism:
- For short lags (h <= 8): Holt's double exponential smoothing via grid search
  on (alpha, beta) minimizing one-step-ahead MAE on the last 20% of history.
  Forecast h steps ahead, clip to 0. No seasonal blend.

- For long lags (h > 8):
  1. seasonal_base = mean of observations within ±14 days of (target_end_date - 364d).
     Fallback: nearest single observation. If none or <= 0, prediction = max(y[-1], 0).
  2. Compute YoY ratios: for each of the last 12 weeks, find the observation
     364 days earlier (±3 days tolerance). If both current and prior are > 0,
     record current/prior.
  3. If >= 3 valid ratios: ratio = median(ratios), capped to [0.75, 1.5].
     Else ratio = 1.0.
  4. prediction = max(0, seasonal_base * ratio).

Applicability: The tightly-capped 12-week ratio retains season-intensity signal
while bounding the correction to a plausible range for early-season levels,
avoiding the over-correction seen with the parent's uncapped 30-week ratio.

Deviation from parent: The parent blended Holt with seasonal anchor for short lags
and used a 30-week uncapped ratio for long lags. This direction uses pure Holt for
short lags (no blend) and a 12-week ratio capped to [0.75, 1.5] for long lags.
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
        # Long lag: annual analogue with tightly-capped YoY ratio (last 12 weeks)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        window_start = analogue_target - pd.Timedelta(days=14)
        window_end = analogue_target + pd.Timedelta(days=14)

        mask = (dates >= window_start) & (dates <= window_end)
        window_values = y[mask]

        if len(window_values) >= 1:
            seasonal_base = float(np.mean(window_values))
        else:
            # Fallback: nearest single observation
            if len(dates) == 0:
                prediction = max(y[-1], 0.0)
                Path("./working").mkdir(exist_ok=True)
                with open("./working/prediction.json", "w") as f:
                    json.dump({"prediction": float(prediction)}, f)
                return
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            seasonal_base = float(y[idx])

        if seasonal_base <= 0:
            prediction = max(y[-1], 0.0)
        else:
            # Compute YoY ratios from last 12 weeks
            n = len(y)
            last_12_start = max(0, n - 12)
            recent_dates = dates[last_12_start:]
            recent_values = y[last_12_start:]

            ratios = []
            for i in range(len(recent_dates)):
                shifted_date = recent_dates[i] - pd.Timedelta(days=364)
                date_diffs = np.abs((dates - shifted_date).total_seconds()) / 86400.0
                min_diff = np.min(date_diffs)
                if min_diff <= 3.0:
                    idx_match = int(np.argmin(date_diffs))
                    prior_value = y[idx_match]
                    current_value = recent_values[i]
                    if current_value > 0 and prior_value > 0:
                        ratios.append(current_value / prior_value)

            if len(ratios) >= 3:
                ratio = float(np.median(ratios))
                ratio = max(0.75, min(1.5, ratio))
            else:
                ratio = 1.0

            prediction = max(0.0, seasonal_base * ratio)

    else:
        # Short lag: Pure Holt grid search, no seasonal blend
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

        holt_fc = holt_forecast_h(y, best_alpha, best_beta, h)
        prediction = max(holt_fc, 0.0)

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