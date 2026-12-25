

```python
"""
Smoothed Multi-Week Seasonal Ratio for weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), instead of using a single-week ratio
(current_obs / ly_current_val), we smooth by averaging the last 3 observations
divided by the mean of the 3 corresponding last-year observations. This reduces
forecast variance when the last observation is an outlier relative to surrounding
weeks.

For long lags (h > 8): uses the annual analogue alone.

Fallback hierarchy:
  1. Smoothed 3-week ratio (main mechanism)
  2. If ly_mean < 10 or any ly_i < 5: fall back to single-week ratio
  3. If single-week ratio also fails (ly_current < 10 or diff > 21): Holt + analogue blend

Applicability: Best when lag is short (h <= 8), same-period-last-year observations
exist within a reasonable distance, and the 3-week last-year mean is sufficiently
large (>= 10).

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


def find_closest_idx(dates, target_date):
    """Find index in dates closest to target_date. Returns (idx, min_diff_days)."""
    date_diffs = np.abs((dates - target_date).total_seconds()) / 86400.0
    idx = int(np.argmin(date_diffs))
    return idx, date_diffs[idx]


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
        # Long lag: use annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)
        idx, _ = find_closest_idx(dates, analogue_target)
        prediction = max(y[idx], 0.0)

    else:
        # Short lag: smoothed multi-week seasonal ratio
        # Step (a): Take the last 3 observations
        if len(y) >= 3:
            recent_3 = y[-3:]
            recent_dates = dates[-3:]
            recent_mean = np.mean(recent_3)
        else:
            recent_mean = y[-1]
            recent_dates = dates[-1:]

        # Step (b): For each of the last 3 dates, find closest obs to (di - 364 days)
        ly_values = []
        ly_diffs = []
        for di in recent_dates:
            ly_target_date = di - pd.Timedelta(days=364)
            idx, diff = find_closest_idx(dates, ly_target_date)
            ly_values.append(y[idx])
            ly_diffs.append(diff)

        ly_values = np.array(ly_values)
        ly_mean = np.mean(ly_values)

        # Step (c): Check validity of smoothed ratio
        smoothed_ratio_valid = (
            ly_mean >= 10.0
            and np.all(ly_values >= 5.0)
            and np.all(np.array(ly_diffs) <= 21.0)
        )

        if smoothed_ratio_valid:
            # Step (d): smoothed_ratio = recent_mean / ly_mean
            smoothed_ratio = recent_mean / ly_mean

            # Step (e): Find ly_target (closest obs to target_end_date - 364d)
            ly_target_target = target_end_date - pd.Timedelta(days=364)
            ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
            ly_target_val = y[ly_target_idx]

            prediction = ly_target_val * smoothed_ratio
        else:
            # Fallback to parent's single-week ratio
            ly_current_target = last_obs_date - pd.Timedelta(days=364)
            ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
            ly_current_val = y[ly_current_idx]

            ly_target_target = target_end_date - pd.Timedelta(days=364)
            ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
            ly_target_val = y[ly_target_idx]

            current_obs = y[-1]

            if ly_current_val >= 10 and ly_current_diff <= 21.0:
                # Single-week ratio
                ratio = current_obs / ly_current_val
                prediction = ly_target_val * ratio
            else:
                # Final fallback: Holt's DEX + analogue blend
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

                analogue_target = target_end_date - pd.Timedelta(days=364)
                idx, min_diff_days = find_closest_idx(dates, analogue_target)

                if min_diff_days > 21.0:
                    prediction = holt_fc
                else:
                    prediction = 0.5 * holt_fc + 0.5 * y[idx]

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