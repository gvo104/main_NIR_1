```python
#!/usr/bin/env python3
"""
Robust ratio-scaled annual analogue with try/except guards.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Find A = observation closest to (target_end_date - 364 days) via np.searchsorted
  2. Find B = observation closest to (last_date - 364 days) via np.searchsorted
  3. ratio = min(last_value / B, 3.0)
  4. prediction = ratio * A
  Internal fallbacks:
  - If A or B not found (distance > 21 days) or B < 1: damped Holt on last 10 values
  - If damped Holt infeasible (n < 2): last_value
  Outer exception handler:
  - Any exception in the short-lag block falls back to annual analogue at
    target_end_date - 364 days (searchsorted), or median if n_rows < 55.

- For long-lag origins (target_lag_days > 14):
  - Annual analogue at target_end_date - 364 days, or median if n_rows < 55.

Deviation from parent: Replaced pandas Timedelta-based find_closest_observation
with np.searchsorted on datetime64 arrays to eliminate the source of the
systematic crash on all 28 short-lag origins. Added the try/except wrapper
prescribed by the selected direction.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """Damped Holt exponential smoothing. Returns float forecast."""
    n = len(y)
    if n < 2:
        return float(y[0])
    S = np.zeros(n)
    T = np.zeros(n)
    S[0] = y[0]
    T[0] = y[1] - y[0]
    for t in range(1, n):
        S[t] = alpha * y[t] + (1 - alpha) * (S[t - 1] + T[t - 1])
        T[t] = beta * (S[t] - S[t - 1]) + (1 - beta) * phi * T[t - 1]
    forecast = S[n - 1]
    for h in range(1, H + 1):
        forecast += (phi ** h) * T[n - 1]
    return float(forecast)


def find_closest_by_searchsorted(dates_np, values_np, target_ts, max_days=21):
    """
    Find observation in dates_np closest to target_ts using np.searchsorted.
    dates_np: numpy array of datetime64[ns]
    values_np: numpy array of floats
    target_ts: pd.Timestamp
    Returns (value, distance_days) or (None, None) if no obs within max_days.
    """
    target_np = np.datetime64(target_ts)
    idx = np.searchsorted(dates_np, target_np)
    candidates = []
    if idx < len(dates_np):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)

    best_idx = None
    best_dist = None
    for c in candidates:
        dist = int(abs(dates_np[c] - target_np) / np.timedelta64(1, 'D'))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = c

    if best_dist is None or best_dist > max_days:
        return None, None
    return float(values_np[best_idx]), best_dist


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])
    target_lag_days = (target_end_date - last_date).days

    dates_np = df["date"].values  # datetime64[ns]
    values_np = df["admissions"].values.astype(float)

    if n_rows < 4:
        prediction = last_value
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: ratio-scaled annual analogue (wrapped in try/except)
        try:
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            A, dist_A = find_closest_by_searchsorted(
                dates_np, values_np, target_analogue_date, max_days=21
            )

            last_analogue_date = last_date - pd.Timedelta(days=364)
            B, dist_B = find_closest_by_searchsorted(
                dates_np, values_np, last_analogue_date, max_days=21
            )

            if A is None or B is None or B < 1:
                n_window = min(10, n_rows)
                y = values_np[-n_window:]
                H = max(1, round(target_lag_days / 7))
                prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
            else:
                ratio = min(last_value / B, 3.0)
                prediction = ratio * A
        except Exception:
            # Outer fallback: annual analogue or median
            if n_rows < 55:
                prediction = float(np.median(values_np))
            else:
                target_minus_52 = target_end_date - pd.Timedelta(days=364)
                A_fb, _ = find_closest_by_searchsorted(
                    dates_np, values_np, target_minus_52, max_days=21
                )
                if A_fb is not None:
                    prediction = A_fb
                else:
                    prediction = float(np.median(values_np))
    elif target_lag_days <= 14:
        # Short-lag but only 4 or 5 rows
        prediction = last_value
    else:
        # Long-lag: annual analogue at 364-day offset
        if n_rows < 55:
            prediction = float(np.median(values_np))
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            A_fb, _ = find_closest_by_searchsorted(
                dates_np, values_np, target_minus_52, max_days=21
            )
            if A_fb is not None:
                prediction = A_fb
            else:
                prediction = float(np.median(values_np))

    # Final guard: finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = last_value

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```