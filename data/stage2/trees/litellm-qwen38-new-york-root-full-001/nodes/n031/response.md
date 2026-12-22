

```python
"""
Holt's double exponential smoothing for short-lag forecasting of weekly
New York influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21 (short-lag branch):
     - Sort history by date, extract admissions series.
     - Initialize Holt's method: level_0 = first value,
       trend_0 = (second - first) if len >= 2 else 0.
     - Iterate with alpha=0.4, beta=0.2:
       level_t = alpha*y_t + (1-alpha)*(level_{t-1} + trend_{t-1})
       trend_t = beta*(level_t - level_{t-1}) + (1-beta)*trend_{t-1}
     - h = lag / 7.0 (forecast horizon in weeks)
     - Forecast = level_T + h * trend_T
     - Clip to nonnegative.
     - Fallback: if history has fewer than 3 rows, use seasonal-ratio logic.
  4. If lag > 21 (long-lag branch):
     - Seasonal naive: closest observation to (target_end_date - 364d)
       within 7 days. Fallback: median of all admissions.
  5. Clamp to nonnegative; replace non-finite with 0.
     If history is empty: prediction = 0.

Applicability: Works for all 35 rolling origins. The short-lag branch
replaces the parent's single-point seasonal ratio with a smoothed level
and trend estimated over the full history via exponential decay weights,
making it robust to single-week noise and adaptive to regime changes.

Deviations: None. Implements planner direction n014-d001 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def _holt_forecast(series, alpha=0.4, beta=0.2, h=2.0):
    """Apply Holt's double exponential smoothing and return h-step-ahead forecast."""
    y = series.values.astype(float)
    n = len(y)

    if n == 1:
        return float(y[0])

    # Initialize
    level = float(y[0])
    trend = float(y[1] - y[0])

    # Iterate from t=1 to n-1
    for t in range(1, n):
        level_t = alpha * y[t] + (1.0 - alpha) * (level + trend)
        trend_t = beta * (level_t - level) + (1.0 - beta) * trend
        level = level_t
        trend = trend_t

    forecast = level + h * trend
    return forecast


def _seasonal_ratio_fallback(history, target_end_date, last_date, last_val):
    """Parent's seasonal-ratio logic as fallback for very short history (< 3 rows)."""
    p_target_date = target_end_date - pd.Timedelta(days=364)
    p_target = _find_closest(history, p_target_date, tol_days=7)

    p_last_date = last_date - pd.Timedelta(days=364)
    p_last = _find_closest(history, p_last_date, tol_days=7)

    if last_val > 0 and p_last is not None and p_last > 0 and p_target is not None:
        factor = min(4.0, max(0.25, p_target / p_last))
        return last_val * factor
    else:
        return last_val


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: Holt's double exponential smoothing
            history_sorted = history.sort_values("date").reset_index(drop=True)
            series = history_sorted["admissions"]
            last_val = float(series.iloc[-1])

            if len(series) < 3:
                # Fallback to seasonal ratio for very short history
                prediction = _seasonal_ratio_fallback(
                    history, target_end_date, last_date, last_val
                )
            else:
                h = max(0.0, lag / 7.0)
                prediction = _holt_forecast(series, alpha=0.4, beta=0.2, h=h)
        else:
            # Long-lag branch: seasonal naive
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```