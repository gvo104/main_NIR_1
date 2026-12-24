

```python
"""
Smoothed multiplicative ratio (median of 3-week ratios) blended with Holt's DEX.

Mechanism: For short lags (h <= 8), compute the interannual severity ratio as the
median of the last min(3, available) weekly ratios (each week's observation divided
by its same-period-last-year counterpart found within 21 days), rather than using a
single-week ratio. This reduces noise from volatile weekly admissions. The smoothed
ratio is multiplied by the LY target value to produce the ratio forecast, which is
then blended with Holt's DEX trend extrapolation at 0.6/0.4 weights.

For long lags (h > 8), uses the annual analogue alone (same as parent).

Fallback: If fewer than 2 valid ratios exist (LY_val < 10 or date diff > 21d),
falls back to the parent's original single-week ratio logic. If even the single-week
ratio is not computable, uses 0.5 * holt_fc + 0.5 * analogue.

Applicability: Best when lag is short (h <= 8), same-period-last-year observations
exist within a reasonable distance, and LY values are sufficiently large (>= 10).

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
        # Short lag: Smoothed Ratio-Holt Trend Blend
        # (a) Compute smoothed multiplicative ratio forecast
        ly_target_target = target_end_date - pd.Timedelta(days=364)
        ly_target_idx, ly_target_diff = find_closest_idx(dates, ly_target_target)
        ly_target_val = y[ly_target_idx]

        # Compute ratios for the last min(3, available) weeks
        n_weeks = min(3, len(y))
        ratios = []

        for t in range(n_weeks):
            obs_idx = len(y) - 1 - t
            obs_date = dates[obs_idx]
            obs_val = y[obs_idx]

            ly_date = obs_date - pd.Timedelta(days=364)
            ly_idx, ly_diff = find_closest_idx(dates, ly_date)
            ly_val = y[ly_idx]

            if ly_val >= 10 and ly_diff <= 21.0:
                ratios.append(obs_val / ly_val)

        # Determine ratio forecast
        ratio_fc = None

        if len(ratios) >= 2:
            # Main mechanism: use median of weekly ratios
            smoothed_ratio = float(np.median(ratios))
            ratio_fc = smoothed_ratio * ly_target_val
        else:
            # Fallback: use parent's original single-week ratio logic
            ly_current_target = last_obs_date - pd.Timedelta(days=364)
            ly_current_idx, ly_current_diff = find_closest_idx(dates, ly_current_target)
            ly_current_val = y[ly_current_idx]

            if ly_current_val >= 10 and ly_current_diff <= 21.0:
                ratio = y[-1] / ly_current_val
                ratio_fc = ly_target_val * ratio

        # (b) Fit Holt's DEX via grid search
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

        # (c) or (d) Blend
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