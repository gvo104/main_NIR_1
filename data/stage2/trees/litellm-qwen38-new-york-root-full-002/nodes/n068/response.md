

```python
"""
Holt-Analogue Blend for Short Lags (n033-d000).

Mechanism:
- For h <= 8 (short lags): Blend Holt's DEX h-step forecast with the annual analogue
  at 50/50 weight. Holt's DEX is fitted via grid search on alpha in [0.1,0.3,0.5,0.7,0.9]
  and beta in [0.01,0.05,0.1,0.3,0.5], minimizing one-step-ahead MAE on the last 20%
  of observations (split at 80th percentile, minimum 2 train points). The annual analogue
  is the closest observation to target_end_date minus 364 days, within 21 days. If no
  analogue is found within 21 days, falls back to pure Holt forecast.

- For h > 8 (long lags): Retains the parent's Level-Scaled Annual Analogue approach
  (analogue scaled by current/last-year peak ratio, capped at 3x).

Fallbacks:
- Fewer than 4 rows: prediction = max(last_obs, 0).
- Short lag, no analogue within 21 days: pure Holt forecast.
- Long lag, no analogue within 365 days: current_obs.

Applicability: Best when recent trend direction and seasonal level information
complement each other, which is typical for short-horizon flu forecasts where
the trend is declining but last year's value provides a seasonal anchor.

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
        # Long lag: Level-Scaled Annual Analogue (from parent)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        val, _ = find_closest_obs(dates, y, analogue_target, max_days=365.0)

        if val is not None:
            # Step 2: current_peak = max admissions in the most recent 26 weeks
            n_weeks = min(26, len(y))
            recent_window = y[-n_weeks:]
            current_peak = float(np.max(recent_window))
            current_peak_local_idx = int(np.argmax(recent_window))
            current_peak_global_idx = len(y) - n_weeks + current_peak_local_idx
            current_peak_date = dates[current_peak_global_idx]

            # Step 3: ly_peak_date = date of current_peak - 364 days
            ly_peak_date = current_peak_date - pd.Timedelta(days=364)

            # Compute ly_peak = max admissions in the 26-week window centered on ly_peak_date
            window_start = ly_peak_date - pd.Timedelta(weeks=13)
            window_end = ly_peak_date + pd.Timedelta(weeks=13)

            mask = (dates >= window_start) & (dates <= window_end)
            if np.any(mask):
                ly_peak = float(np.max(y[mask]))
            else:
                ly_peak = 0.0

            # Step 4: Compute ratio
            if ly_peak < 1.0:
                ratio = 1.0
            else:
                ratio = min(current_peak / ly_peak, 3.0)

            # Step 5: prediction = annual_analogue * ratio
            prediction = val * ratio
        else:
            # Step 6: If no annual analogue found, fall back to current_obs
            prediction = current_obs

        prediction = max(prediction, 0.0)

    else:
        # Short lag: Holt-Analogue Blend (new mechanism per direction n033-d000)
        # Step 1: Fit Holt's DEX via grid search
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

        holt_forecast = holt_forecast_h(y, best_alpha, best_beta, h)

        # Step 2: Find the annual analogue (closest obs to target_end_date - 364d, within 21 days)
        analogue_target = target_end_date - pd.Timedelta(days=364)
        analogue_val, _ = find_closest_obs(dates, y, analogue_target, max_days=21.0)

        # Step 3: Blend or fallback
        if analogue_val is not None:
            prediction = 0.5 * holt_forecast + 0.5 * analogue_val
        else:
            prediction = holt_forecast

        # Step 4: Clip to nonnegative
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
```