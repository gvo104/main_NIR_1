

```python
"""
Level-shifted prior-year seasonal lookup for weekly California influenza
hospital admissions.

Primary mechanism (target_lag_days >= 91):
- prior_target: observation closest to target_end_date - 364 days (within 21 days)
- prior_same: observation closest to last_date - 364 days (within 7 days)
- current: the last observation value
- shift = current - prior_same (level difference between current and prior season)
- If prior_target > 0, clip shift to [-0.75*prior_target, 0.75*prior_target]
- prediction = prior_target + shift

This captures the idea that if the current season is running above (or below)
last year at the same calendar point, the target week should also be adjusted
by that level shift.

Fallback chain (when target_lag_days < 91 or level-shift branch fails):
1. Holt-Winters additive seasonal (period=52, damped trend) if n >= 104
2. Recency-weighted multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k))
3. Overall mean

All date alignment uses calendar dates from task.json, never row offsets.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days):
    """Find the value of the observation closest to anchor_date within max_days.
    Returns None if no observation is within max_days."""
    date_diffs = np.abs((dates - anchor_date).days)
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight by exp(-0.5*k). Return weighted average.
    Returns None if no observations found in any year.
    """
    values = []
    weights = []

    for k in range(1, 4):
        anchor_date = target_end_date - pd.Timedelta(days=364 * k)
        date_diffs = np.abs((dates - anchor_date).days).values
        mask = date_diffs <= 21
        if np.any(mask):
            w_k = np.exp(-0.5 * k)
            for i in np.where(mask)[0]:
                values.append(y[i])
                weights.append(w_k)

    if not values:
        return None

    values = np.array(values)
    weights = np.array(weights)
    total_weight = np.sum(weights)
    if total_weight == 0:
        return None
    prediction = np.sum(values * weights) / total_weight
    return float(prediction)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date (safety filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Primary mechanism: Level-shifted prior-year seasonal lookup
    if target_lag_days >= 91:
        # prior_target: closest observation to target_end_date - 364 within 21 days
        anchor_prior_target = target_end_date - pd.Timedelta(days=364)
        prior_target = find_closest_value(dates, y, anchor_prior_target, 21)

        # prior_same: closest observation to last_date - 364 within 7 days
        anchor_prior_same = last_date - pd.Timedelta(days=364)
        prior_same = find_closest_value(dates, y, anchor_prior_same, 7)

        current = float(y[-1])

        if prior_target is not None and prior_same is not None:
            shift = current - prior_same
            if prior_target > 0:
                max_shift = 0.75 * prior_target
                shift = float(np.clip(shift, -max_shift, max_shift))
            prediction = prior_target + shift
            if not np.isfinite(prediction):
                prediction = None

    # Fallback chain
    if prediction is None or not np.isfinite(prediction):
        # Try Holt-Winters if we have enough data (at least 2 full seasons)
        if n >= 104:
            try:
                from statsmodels.tsa.holtwinters import ExponentialSmoothing

                target_lag_weeks = max(1, round(target_lag_days / 7))
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=52,
                    initialization_method="estimated",
                )
                fitted = model.fit()
                forecast = fitted.forecast(target_lag_weeks)
                prediction = float(forecast[-1])
            except Exception:
                prediction = None

        # Recency-weighted multi-year seasonal lookup
        if prediction is None or not np.isfinite(prediction):
            prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

        # Final fallback: overall mean
        if prediction is None or not np.isfinite(prediction):
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```