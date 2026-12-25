

```python
"""
YoY seasonal ratio for short-lag origins (7-21 days), with Holt-Winters
and multi-year seasonal lookup as fallbacks.

Primary mechanism (7 <= target_lag_days <= 21):
- v_last = last observed admissions value
- v_pt = admissions on the date closest to (target_end_date - 364 days), within 21 days
- v_pl = admissions on the date closest to (last_date - 364 days), within 21 days
- If v_pl > 0: prediction = v_last * clip(v_pt / v_pl, 0.5, 3.0)
- If v_pl <= 0 and v_pt > 0: prediction = v_pt
- Rationale: When the last observation is only 1-3 weeks before the target,
  the prior-year ratio over the same calendar gap is more responsive than
  Holt-Winters, especially when the current season is rising or falling
  faster than the historical average.

Fallback (target_lag_days outside 7-21, or YoY ratio produces no finite value):
1. Holt-Winters additive 52-week seasonal, damped trend (if n >= 104)
2. Recency-weighted multi-year seasonal lookup (k=1,2,3, weights exp(-0.5*k))
3. Overall mean

All predictions clipped to finite nonnegative values.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(dates, y, anchor_date, max_days=21):
    """
    Find the admissions value on the date closest to anchor_date,
    provided it is within max_days. Returns None if no observation
    is within the window.
    """
    date_diffs = np.abs((dates - anchor_date).days).values
    min_diff = np.min(date_diffs)
    if min_diff > max_days:
        return None
    idx = int(np.argmin(date_diffs))
    return float(y[idx])


def multi_year_seasonal_lookup(dates, y, target_end_date):
    """
    For each year offset k=1,2,3, find observations within ±21 days of
    target_end_date - k*364. Weight each by exp(-0.5*k).
    Return the weighted average, or None if no observations found.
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
    return float(np.sum(values * weights) / total_weight)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date (defensive filter)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_days = (target_end_date - last_date).days

    prediction = None

    # Primary: YoY seasonal ratio for short lags (7-21 days)
    if 7 <= target_lag_days <= 21:
        v_last = float(y[-1])

        # v_pt: admissions closest to target_end_date - 364 days
        anchor_pt = target_end_date - pd.Timedelta(days=364)
        v_pt = find_closest_value(dates, y, anchor_pt, max_days=21)

        # v_pl: admissions closest to last_date - 364 days
        anchor_pl = last_date - pd.Timedelta(days=364)
        v_pl = find_closest_value(dates, y, anchor_pl, max_days=21)

        if v_pt is not None and v_pl is not None:
            if v_pl > 0:
                ratio = v_pt / v_pl
                ratio = float(np.clip(ratio, 0.5, 3.0))
                prediction = v_last * ratio
            elif v_pt > 0:
                prediction = v_pt

    # Fallback 1: Holt-Winters if n >= 104
    if prediction is None or not np.isfinite(prediction):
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

    # Fallback 2: recency-weighted multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Fallback 3: overall mean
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