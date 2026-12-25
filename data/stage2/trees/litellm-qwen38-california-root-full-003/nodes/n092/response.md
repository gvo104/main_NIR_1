

```python
"""
Pure seasonal naive for long-lag origins in weekly California influenza
hospital admissions forecasting.

Primary mechanism (target_lag_days >= 91):
- prediction = observation closest to target_end_date - 364 days (within 21 days)
This is a direct seasonal naive: use last year's value at the same calendar
position. The parent's level-shift (comparing off-season to prior-year
off-season and applying that shift to peak-season) was inflating forecasts
by ~125 units on long-lag origins. Removing it should reduce MAE.

Fallback chain (when target_lag_days < 91 or seasonal naive returns None):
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

    # Primary mechanism: Pure seasonal naive (prior-year value at same calendar position)
    if target_lag_days >= 91:
        anchor_prior_target = target_end_date - pd.Timedelta(days=364)
        prediction = find_closest_value(dates, y, anchor_prior_target, 21)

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