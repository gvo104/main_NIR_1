

```python
"""
Repair short-lag branch to use scaled seasonal analogue for weekly Florida influenza
hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine short-lag vs long-lag using data_lag = (target_end_date - L).days,
   where L is the last observation date.
   - If data_lag > 42: long-lag, forecast = A directly.
   - If data_lag <= 42: short-lag, use scaled seasonal analogue.
5. For short-lag origins:
   a. L_ly = L - 364 days. Find E at L_ly (exact, ±14-day nearest).
   b. If E found, E > 0, and |L_ly - lookup_date| <= 42:
      scale = V / E, clamped to [0.2, 5.0]; forecast = A * scale.
   c. Else: forecast = A.
6. Clamp forecast to max(0, forecast).
7. Fallback: if history has fewer than 8 rows, use median of all values as A.

Deviation from parent: The parent computed lag_diff = (L - lookup_date).days, which for
short-lag origins yields ~350 days (since L is near target_end_date and lookup_date is
364 days before target_end_date). This caused the > 42 test to always classify short-lag
origins as long-lag, reverting to raw A and inflating MAE from 369.16 to 667.29. The fix
uses data_lag = (target_end_date - L).days, which correctly measures how stale the last
observation is relative to the target week.

Deterministic. No training required. Runs in well under 1 second per origin.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

    # ±window_days nearest
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        candidates = candidates.sort_values("distance")
        return float(candidates.iloc[0]["admissions"]), True

    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for very short history
    if len(df) < 8:
        A = float(df["admissions"].median())
        forecast = max(0.0, A)
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        A = float(df["admissions"].median())

    # Step 3: Get last observation
    L = df.iloc[-1]["date"]
    V = float(df.iloc[-1]["admissions"])

    # Step 4: Determine short-lag vs long-lag using data_lag
    # data_lag measures how many days the last observation lags behind the target week
    data_lag = (target_end_date - L).days

    if data_lag > 42:
        # Long-lag: use raw annual analogue A directly (no season-intensity ratio)
        forecast = A
    else:
        # Short-lag: scaled seasonal analogue with proximity guard
        L_ly = L - pd.Timedelta(days=364)
        E, found_E = find_value_at_date(df, L_ly, window_days=14)

        if found_E and E > 0:
            proximity_days = abs((L_ly - lookup_date).days)
            if proximity_days <= 42:
                scale = V / E
                scale = max(0.2, min(5.0, scale))
                forecast = A * scale
            else:
                forecast = A
        else:
            forecast = A

    # Step 5: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```