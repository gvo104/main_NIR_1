

```python
"""
Pure Holt (short lag) + Trimmed-mean seasonal ratio scaled annual analogue (long lag).

Mechanism:
- For short lags (h <= 8): Pure Holt's method with grid search over (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of history.
  prediction = max(L + h*T, 0).
- For long lags (h > 8): Scale the annual analogue by the ratio of trimmed means
  of the top 25% values in each 26-week window.
  a. Find the annual analogue: value closest to (target_end_date - 364 days),
     searching ±7 days first, then ±14, then closest overall.
  b. this_year_trimmed = mean of top max(4, ceil(0.25*n)) values in the 26-week
     window ending at last_obs_date.
  c. last_year_ref_date = last_obs_date - 364 days.
     last_year_trimmed = mean of top max(4, ceil(0.25*n)) values in the 26-week
     window ending at last_year_ref_date.
  d. ratio = this_year_trimmed / last_year_trimmed (if last_year_trimmed > 0 and
     both windows non-empty). Otherwise ratio = 1.0.
  e. prediction = ratio * annual_analogue, clamped to >= 0.

Rationale: A single extreme week can distort the peak ratio by 20-50%, while a
trimmed mean over the top 25% (6-7 weeks) is more stable. This provides more
reliable inter-annual scaling on long-lag origins, reducing occasional large
errors from outlier-driven ratio distortion.

Deviation: None from the assigned direction.
"""

import json
import math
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


def find_closest_obs(dates, y, target_date, max_days=None):
    """
    Find the observation closest to target_date.
    If max_days is given, only return if within that tolerance.
    Returns (value, distance_days) or (None, inf).
    """
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    min_diff = np.min(date_diffs)
    if max_days is not None and min_diff > max_days:
        return None, np.inf
    idx = int(np.argmin(date_diffs))
    return float(y[idx]), float(min_diff)


def trimmed_mean_top(values):
    """
    Compute the mean of the top max(4, ceil(0.25*n)) values.
    If fewer than 4 observations, return the mean of all available values.
    Returns None if values is empty.
    """
    n = len(values)
    if n == 0:
        return None
    if n < 4:
        return float(np.mean(values))
    n_top = max(4, math.ceil(0.25 * n))
    n_top = min(n_top, n)  # safety
    sorted_vals = np.sort(values)[::-1]
    return float(np.mean(sorted_vals[:n_top]))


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
        prediction = max(float(y[-1]), 0.0)

    elif h > 8:
        # Long lag: trimmed-mean ratio scaled annual analogue

        # (a) Find annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Try ±7 days first
        annual_analogue, _ = find_closest_obs(dates, y, analogue_date, max_days=7)
        if annual_analogue is None:
            # Fallback: ±14 days
            annual_analogue, _ = find_closest_obs(dates, y, analogue_date, max_days=14)
        if annual_analogue is None:
            # Fallback: closest overall
            annual_analogue, _ = find_closest_obs(
                dates, y, analogue_date, max_days=None
            )

        # (b) this_year_trimmed = trimmed mean in 26 weeks ending at last_obs_date
        this_year_window_start = last_obs_date - pd.Timedelta(days=182)
        this_year_mask = (dates >= this_year_window_start) & (dates <= last_obs_date)
        this_year_values = y[this_year_mask]

        this_year_trimmed = trimmed_mean_top(this_year_values)

        # (c) last_year_ref_date = last_obs_date - 364 days
        last_year_ref_date = last_obs_date - pd.Timedelta(days=364)
        last_year_window_start = last_year_ref_date - pd.Timedelta(days=182)
        last_year_mask = (dates >= last_year_window_start) & (
            dates <= last_year_ref_date
        )
        last_year_values = y[last_year_mask]

        last_year_trimmed = trimmed_mean_top(last_year_values)

        # (d) Compute prediction
        if (
            this_year_trimmed is not None
            and last_year_trimmed is not None
            and last_year_trimmed > 0
        ):
            ratio = this_year_trimmed / last_year_trimmed
            prediction = ratio * annual_analogue
        else:
            # Fallback: use unscaled annual analogue
            prediction = annual_analogue

        # (e) Clamp
        prediction = max(float(prediction), 0.0)

    else:
        # Short lag: Pure Holt grid search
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
        prediction = max(float(prediction), 0.0)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = max(float(y[-1]), 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```