

```python
"""
Capped long-lag interannual adjustment for weekly NY influenza hospital admissions.

Mechanism:
- For h <= 8 (short lag): Fit Holt's DEX with grid search over (alpha, beta)
  minimizing one-step-ahead MAE on the last 20% of data. Blend 50/50 with
  the annual analogue (closest obs to target_end_date - 364d, or -728d within 21d).

- For h > 8 (long lag): The last released week is the only current-year signal.
  Scale the prior-year target (raw_anchor) by a capped current/LY-last-week ratio.
  The ratio is capped to [0.5, 2.0] to prevent extreme overreaction.
  Blend 50/50 between raw_anchor and the adjusted value.

Applicability: Best when the long-lag scenario (h > 8) has a meaningful current-year
observation that differs from the same period last year, and the prior-year target
week exists in history.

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
    """Fit on y[:split_idx], generate one-step-ahead forecasts for y[split_idx:]."""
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
        # Long lag branch: Capped interannual adjustment
        # Step 1: Find raw_anchor
        # Try target_end_date - 364d first
        anchor_target_1 = target_end_date - pd.Timedelta(days=364)
        idx1, diff1 = find_closest_idx(dates, anchor_target_1)

        if diff1 <= 21.0:
            raw_anchor = y[idx1]
        else:
            # Try target_end_date - 728d
            anchor_target_2 = target_end_date - pd.Timedelta(days=728)
            idx2, diff2 = find_closest_idx(dates, anchor_target_2)
            if diff2 <= 21.0:
                raw_anchor = y[idx2]
            else:
                # Fallback: median of last 12 weeks
                n_last = min(12, len(y))
                raw_anchor = np.median(y[-n_last:])

        # Step 2: Find current and ly_current
        current = y[-1]
        ly_current_target = last_obs_date - pd.Timedelta(days=364)
        ly_idx, ly_diff = find_closest_idx(dates, ly_current_target)

        if ly_diff <= 21.0 and y[ly_idx] >= 5.0:
            ly_current = y[ly_idx]
            ratio = current / ly_current
            capped_ratio = min(max(ratio, 0.5), 2.0)
            adjusted = raw_anchor * capped_ratio
            prediction = 0.5 * raw_anchor + 0.5 * adjusted
        else:
            # ly_current missing or too small, use raw_anchor
            prediction = raw_anchor

    else:
        # Short lag branch: Holt DEX + anchor blend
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

        # Find anchor: closest to target_end_date - 364d, else -728d within 21d
        anchor_target_1 = target_end_date - pd.Timedelta(days=364)
        idx1, diff1 = find_closest_idx(dates, anchor_target_1)

        if diff1 <= 21.0:
            anchor = y[idx1]
        else:
            anchor_target_2 = target_end_date - pd.Timedelta(days=728)
            idx2, diff2 = find_closest_idx(dates, anchor_target_2)
            if diff2 <= 21.0:
                anchor = y[idx2]
            else:
                anchor = None

        if anchor is not None:
            prediction = 0.5 * holt_fc + 0.5 * anchor
        else:
            prediction = holt_fc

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