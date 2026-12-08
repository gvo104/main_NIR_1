```python
#!/usr/bin/env python3
"""
Ratio-scaled annual analogue for short-lag origins, with damped Holt fallback.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Find A = observation closest to (target_end_date - 364 days)
  2. Find B = observation closest to (last_date - 364 days)
  3. ratio = last_observed_value / B (capped at 3.0)
  4. prediction = ratio * A
  This captures the seasonal shape from last year while scaling by the
  year-over-year level change at the last observed date.

  Fallbacks:
  - If B < 1: fall back to damped Holt
  - If no observation within 21 days of the analogue date: fall back to damped Holt

- For long-lag origins (target_lag_days > 14): retain parent's logic
  (annual analogue at target - 364, or median if n_rows < 55).

Deviation from plan: None material. The implementation follows the plan exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """Damped Holt exponential smoothing."""
    n = len(y)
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

    return forecast


def find_closest_observation(df, target_date, max_days=21):
    """
    Find the observation in df closest to target_date.
    Returns (value, distance_in_days) or (None, None) if no obs within max_days.
    """
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_dist = date_diffs.loc[idx]
    if min_dist > max_days:
        return None, None
    return float(df.loc[idx, "admissions"]), int(min_dist)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_date = df["date"].iloc[-1]
    last_value = float(df["admissions"].iloc[-1])
    target_lag_days = (target_end_date - last_date).days

    if n_rows < 4:
        # Fallback: too few rows for any meaningful forecast
        prediction = last_value
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: ratio-scaled annual analogue
        # Step 1: Find A (annual analogue for target date)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, dist_A = find_closest_observation(df, target_analogue_date, max_days=21)

        # Step 2: Find B (annual analogue for last observed date)
        last_analogue_date = last_date - pd.Timedelta(days=364)
        B, dist_B = find_closest_observation(df, last_analogue_date, max_days=21)

        if A is None or B is None or B < 1:
            # Fallback to damped Holt
            n_window = min(10, n_rows)
            y = df["admissions"].tail(n_window).values.astype(float)
            H = max(1, round(target_lag_days / 7))
            prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        else:
            ratio = last_value / B
            # Cap ratio at 3.0 to avoid extreme scaling from near-zero denominator
            if ratio > 3.0:
                ratio = 3.0
            prediction = ratio * A
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = last_value
    else:
        # Long-lag: annual analogue at 364-day (52-week) offset
        if n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx = date_diffs.idxmin()
            prediction = float(df.loc[idx, "admissions"])

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = last_value

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```