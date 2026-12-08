#!/usr/bin/env python3
"""
Ratio-scaled annual analogue for short-lag origins, with damped Holt fallback.

Mechanism:
- For short-lag origins (target_lag_days <= 14 and n_rows >= 6):
  1. Find A = observation closest to (target_end_date - 364 days) using np.searchsorted
  2. Find B = observation closest to (last_date - 364 days) using np.searchsorted
  3. ratio = last_observed_value / B (capped at 3.0)
  4. prediction = ratio * A

  Fallbacks:
  - If B < 1 or A/B not found within 21 days: fall back to damped Holt
  - If n_rows < 2: use last_value

- For long-lag origins (target_lag_days > 14):
  - If n_rows < 55: median of all values
  - Else: annual analogue at target - 364 days (searchsorted), or median if not found

Deviation from parent: Replaced pandas idxmin-based date search with numpy searchsorted
to eliminate the pandas indexing edge case that caused the execution crash.
"""

import json
import os

import numpy as np
import pandas as pd


def damped_holt_forecast(y, alpha, beta, phi, H):
    """Damped Holt exponential smoothing."""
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
        forecast += (phi**h) * T[n - 1]

    return float(forecast)


def get_closest_value(dates_np, vals_np, target_ts, max_days=21):
    """
    Find the value in vals_np whose date is closest to target_ts.
    Uses np.searchsorted for efficient and robust lookup.
    Returns the float value, or None if no observation within max_days.
    """
    target_np = np.datetime64(target_ts)
    idx = np.searchsorted(dates_np, target_np)

    best_dist = np.inf
    best_val = None

    candidates = []
    if idx > 0:
        candidates.append(idx - 1)
    if idx < len(dates_np):
        candidates.append(idx)

    for c in candidates:
        diff = dates_np[c] - target_np
        dist = abs(int(diff / np.timedelta64(1, "D")))
        if dist < best_dist:
            best_dist = dist
            best_val = vals_np[c]

    if best_dist > max_days:
        return None
    return float(best_val)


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

    # Prepare numpy arrays for fast searchsorted-based lookups
    dates_np = df["date"].values  # numpy datetime64[ns] array
    vals_np = df["admissions"].values.astype(float)

    if n_rows < 4:
        prediction = last_value
    elif target_lag_days <= 14 and n_rows >= 6:
        # Short-lag: ratio-scaled annual analogue
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A = get_closest_value(dates_np, vals_np, target_analogue_date, max_days=21)

        last_analogue_date = last_date - pd.Timedelta(days=364)
        B = get_closest_value(dates_np, vals_np, last_analogue_date, max_days=21)

        if A is None or B is None or B < 1:
            # Fallback to damped Holt
            n_window = min(10, n_rows)
            y = vals_np[-n_window:]
            H = max(1, round(target_lag_days / 7))
            prediction = damped_holt_forecast(y, 0.5, 0.3, 0.85, H)
        else:
            ratio = last_value / B
            if ratio > 3.0:
                ratio = 3.0
            prediction = ratio * A
    elif target_lag_days <= 14:
        # Short-lag but insufficient rows (4 or 5): use last observed value
        prediction = last_value
    else:
        # Long-lag: annual analogue at 364-day offset
        if n_rows < 55:
            prediction = float(np.median(vals_np))
        else:
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            pred_val = get_closest_value(
                dates_np, vals_np, target_minus_52, max_days=21
            )
            if pred_val is None:
                prediction = float(np.median(vals_np))
            else:
                prediction = pred_val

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
