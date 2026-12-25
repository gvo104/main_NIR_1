

```python
"""
Holt-Seasonal blend for short lags in weekly NY influenza hospital admissions.

Mechanism: For h <= 8 (short lag), fit Holt's exponential smoothing (double
exponential) with parameters selected by minimizing one-step-ahead MAE on the
last 20% of the series (at least 2 training and 1 validation rows; tie-break
lower alpha then lower beta). Forecast h steps ahead from the final level and
trend. Find the seasonal anchor: the observation closest to target_end_date -
364 days; if farther than 21 days, try target_end_date - 728 days. If an anchor
exists within 21 days, prediction = 0.5 * holt_forecast + 0.5 * anchor_value.
Otherwise, use holt_forecast alone.

For h > 8 (long lag), use the seasonal anchor alone. If no anchor is available
(within 21 days of either 364d or 728d prior), fall back to the median of the
last 12 weeks (or all available if fewer).

Edge cases: If fewer than 4 observations, use the last observation.

Applicability: Best when the target week is within ~8 weeks of the last
observation and same-period-last-year data exists. The Holt component captures
local trend (e.g., seasonal upswing), while the seasonal anchor provides a
level reference from the prior year's epidemic.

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


def find_seasonal_anchor(dates, y, target_end_date):
    """
    Find seasonal anchor: closest obs to target_end_date - 364d.
    If farther than 21d, try target_end_date - 728d.
    Returns (value, diff_days) or (None, None) if no anchor within 21d.
    """
    # Try 364 days prior
    anchor_target = target_end_date - pd.Timedelta(days=364)
    idx, diff = find_closest_idx(dates, anchor_target)
    if diff <= 21.0:
        return y[idx], diff

    # Try 728 days prior
    anchor_target_2 = target_end_date - pd.Timedelta(days=728)
    idx_2, diff_2 = find_closest_idx(dates, anchor_target_2)
    if diff_2 <= 21.0:
        return y[idx_2], diff_2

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

    # Compute horizon in weeks
    h = int(round((target_end_date - last_obs_date).days / 7.0))
    h = max(h, 1)

    # Edge case: too few observations
    if len(y) < 4:
        prediction = max(y[-1], 0.0)

    elif h > 8:
        # Long lag: use seasonal anchor alone
        anchor_val, _ = find_seasonal_anchor(dates, y, target_end_date)
        if anchor_val is not None:
            prediction = max(anchor_val, 0.0)
        else:
            # Fallback: median of last 12 weeks (or all if fewer)
            n_use = min(12, len(y))
            prediction = max(np.median(y[-n_use:]), 0.0)

    else:
        # Short lag: Holt + seasonal anchor blend
        # Step 1: Fit Holt with parameter selection via one-step-ahead MAE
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

        # Step 2: Find seasonal anchor
        anchor_val, _ = find_seasonal_anchor(dates, y, target_end_date)

        if anchor_val is not None:
            prediction = 0.5 * holt_fc + 0.5 * anchor_val
        else:
            prediction = holt_fc

        prediction = max(prediction, 0.0)

    # Safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = max(y[-1], 0.0)
    prediction = max(prediction, 0.0)

    # Write output
    Path("./working").mkdir(exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```