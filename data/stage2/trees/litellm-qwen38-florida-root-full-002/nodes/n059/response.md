

```python
"""
Bounded 10% recency correction for long-lag annual analogue for weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv. Filter history to date <= issue_date.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine data_lag = (target_end_date - L).days where L is the last observation date.
5. If data_lag <= 42 (short-lag): use the scaled seasonal analogue with proximity guard.
   - L_ly = L - 364 days; find E at L_ly (exact, ±14-day nearest).
   - If E found, E > 0, and |L_ly - lookup_date| <= 42: forecast = A * clamp(V/E, 0.2, 5.0).
   - Else: forecast = A.
6. If data_lag > 42 (long-lag): apply bounded 10% recency correction.
   - forecast = A + 0.10 * (V - A) = 0.9*A + 0.1*V.
   - If V is missing/NaN, use A.
7. Clamp forecast to nonnegative. Write JSON.

Rationale: The parent uses raw A for all origins where the last observation is more than 42 days
after the lookup date. This direction redefines the long-lag condition as data_lag > 42 (last
observation more than 42 days before target) and applies a small 10% pull toward the latest
observation V. This reduces level bias for the ~7 long-lag origins where the last data is from
spring (March-April) and the target is in autumn/winter, while keeping the seasonal anchor A
dominant (90% weight). The 10% weight is small enough to avoid n013's large spring-ratio errors.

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
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history.csv and filter to observations published by issue_date
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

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

    # Step 4: Determine long-lag vs short-lag based on data_lag
    data_lag = (target_end_date - L).days

    if data_lag <= 42:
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
    else:
        # Long-lag: bounded 10% recency correction toward latest observation
        if pd.notna(V):
            forecast = A + 0.10 * (V - A)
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