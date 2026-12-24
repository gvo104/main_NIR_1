

```python
"""
Local trend extrapolation around annual analogue for long-lag forecasting
of weekly NY influenza hospital admissions.

Mechanism: For short lags (h <= 8), the parent's Ratio-Holt Trend Blend is
preserved unchanged. For long lags (h > 8), instead of using the single annual
analogue point, we fit a local linear trend to the observations nearest the
annual analogue date (target_end_date - 364d). Specifically:
  1. Find the 5 observations in history nearest to the analogue date.
  2. If at least 3 of those 5 fall within ±21 days of the analogue date,
     fit OLS regression of admissions on (obs_date - analogue_target).days.
     The intercept (fitted value at x=0) is the trend-adjusted estimate.
  3. Blend: prediction = 0.5 * intercept + 0.5 * y_closest (single closest obs).
  4. If fewer than 3 points within ±21d, fall back to the single closest
     observation (parent behavior).

Applicability: Best when the long-lag target's analogue date has sufficient
surrounding observations to estimate a local slope. This captures seasonal
trajectory (rising/falling phase) that a single point discards, improving
forecasts where the seasonal curve is in a rising or falling phase.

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
        # Long lag: local trend extrapolation around annual analogue
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Compute distance from each observation to the analogue target
        date_diffs = np.abs((dates - analogue_target).total_seconds()) / 86400.0

        # Find the 5 observations nearest to analogue_target
        nearest_indices = np.argsort(date_diffs)[:5]

        # Check how many of those 5 are within ±21 days
        within_21_mask = date_diffs[nearest_indices] <= 21.0
        within_21_indices = nearest_indices[within_21_mask]

        if len(within_21_indices) >= 3:
            # Fit OLS: y = a + b*x where x = (obs_date - analogue_target).days
            x = ((dates[within_21_indices] - analogue_target).total_seconds() / 86400.0)
            y_obs = y[within_21_indices]

            # OLS via least squares
            X = np.vstack([np.ones_like(x), x]).T
            coeffs, _, _, _ = np.linalg.lstsq(X, y_obs, rcond=None)
            intercept = coeffs[0]  # Fitted value at x=0 (the analogue date)

            # Single closest observation value
            closest_idx = nearest_indices[0]
            y_closest = y[closest_idx]

            # Blend: 0.5 * trend-adjusted intercept + 0.5 * closest point
            prediction = 0.5 * intercept + 0.5 * y_closest
        else:
            # Fallback: single closest analogue (parent behavior)
            idx, _ = find_closest_idx(dates, analogue_target)
            prediction = y[idx]

        prediction = max(prediction, 0.0)

    else:
        # Short lag: Ratio-Holt Trend Blend (unchanged from parent)
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
        ly_current_val = y[ly_current_idx]

        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
        ly_target_val = y[ly_target_idx]

        current_obs = y[-1]

        ratio_fc = None
        if ly_current_val >= 10 and ly_current_diff <= 21.0:
            ratio = current_obs / ly_current_val
            ratio_fc = ly_target_val * ratio

        # Fit Holt's DEX via grid search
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

        if ratio_fc is not None:
            # Main mechanism: 0.6 * ratio + 0.4 * holt
            prediction = 0.6 * ratio_fc + 0.4 * holt_fc
        else:
            # Fallback: 0.5 * holt + 0.5 * analogue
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