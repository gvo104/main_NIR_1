

```python
"""
Season-intensity-scaled annual analogue for long-lag origins.

Mechanism:
- For short lags (h <= 8): Pure Holt's linear trend method via grid search over
  alpha and beta, minimizing one-step-ahead MAE on the last 20% of history.
  Forecast = L + h*T.
- For long lags (h > 8):
  1. Find the annual analogue: closest observation to (target_end_date - 364 days)
     within ±7 days, then ±14 days, then any distance.
  2. Compute current_season_peak: max admissions over the last 26 rows.
  3. Compute last_year_peak: max admissions over rows whose dates fall in
     [d_min - 364d, d_max - 364d] where [d_min, d_max] is the date range of
     the last 26 rows.
  4. ratio = current_season_peak / last_year_peak (or 1.0 if last_year_peak = 0).
  5. Forecast = analogue_value * ratio, clipped to >= 0.

Applicability: The scaling captures relative season severity. When the current
season is notably stronger or weaker than the analogue year, the raw analogue
underestimates or overestimates. The peak ratio adjusts for this intensity
difference, improving forecasts on long-lag origins where the seasonal phase
is well-established but the magnitude differs from the prior year.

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


def find_closest_obs_value(dates, y, target_date, max_days):
    """Find the observation closest to target_date within max_days. Return value or None."""
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    min_diff = np.min(date_diffs)
    if min_diff <= max_days:
        idx = int(np.argmin(date_diffs))
        return float(y[idx])
    return None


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
        # Long lag: season-intensity-scaled annual analogue

        # Step a: Find the annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        val = find_closest_obs_value(dates, y, analogue_target, max_days=7)
        if val is None:
            val = find_closest_obs_value(dates, y, analogue_target, max_days=14)
        if val is None:
            # Fallback: single closest observation regardless of distance
            date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0
            idx = int(np.argmin(date_diffs))
            val = float(y[idx])

        # Step b: Compute current_season_peak (max of last 26 rows)
        n = len(y)
        window = min(26, n)
        last_26 = y[-window:]
        current_season_peak = float(np.max(last_26))

        # Step c: Compute last_year_peak
        # Date range of the last 26 rows
        d_min = dates[-window]
        d_max = dates[-1]

        # Window shifted back by 364 days
        window_start = d_min - pd.Timedelta(days=364)
        window_end = d_max - pd.Timedelta(days=364)

        # Find all history rows in [window_start, window_end]
        mask = (dates >= window_start) & (dates <= window_end)
        if np.any(mask):
            last_year_peak = float(np.max(y[mask]))
        else:
            last_year_peak = 0.0

        # Step d: Compute ratio
        if last_year_peak > 0:
            ratio = current_season_peak / last_year_peak
        else:
            ratio = 1.0

        # Step e: Forecast
        prediction = val * ratio
        prediction = max(prediction, 0.0)

    else:
        # Short lag: pure Holt via grid search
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