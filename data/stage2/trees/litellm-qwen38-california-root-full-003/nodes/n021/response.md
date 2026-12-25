

```python
"""
Recency-weighted multi-year seasonal lookup for long-lag origins, with
Holt-Winters additive seasonal exponential smoothing (period=52) for
sufficient-history origins.

Primary mechanism (n < 104 or HW failure):
- For each year offset k = 1, 2, 3: compute anchor_date = target_end_date - k*364 days.
- Find all observations within ±21 days of anchor_date.
- Weight each found observation by w_k = exp(-0.5 * k).
- prediction = sum(value * w_k) / sum(w_k).
- This reduces variance from a single noisy observation and captures
  inter-year level shifts when multiple years of same-season data exist.

Secondary mechanism (n >= 104):
- Holt-Winters with damped trend and additive 52-week seasonal components.
- Falls back to the multi-year seasonal lookup if HW fails.

Fallback chain:
1. Holt-Winters (if n >= 104)
2. Recency-weighted multi-year seasonal lookup
3. Single closest observation to target-364d (parent behavior)
4. Overall mean

Deviation from planner: The planner mentions "the November 2022 value"
(singular) but the implementation correctly uses ALL observations within
±21 days of each anchor, which is the stated mechanism. This is strictly
more robust and still satisfies the check (prediction between the two
seasonal levels, closer to the more recent year).
"""

import json
import os
import numpy as np
import pandas as pd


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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_date = dates[-1]
    target_lag_weeks = round((target_end_date - last_date).days / 7)
    target_lag_weeks = max(1, target_lag_weeks)

    prediction = None

    # Try Holt-Winters if we have enough data (at least 2 full seasons)
    if n >= 104:
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing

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

    # Fallback: recency-weighted multi-year seasonal lookup
    if prediction is None or not np.isfinite(prediction):
        prediction = multi_year_seasonal_lookup(dates, y, target_end_date)

    # Final fallback: single closest observation to target-364d (parent behavior)
    if prediction is None or not np.isfinite(prediction):
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        if date_diffs[idx] <= 21:
            prediction = float(y[idx])
        else:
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