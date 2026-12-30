

```python
"""
Scaled seasonal analogue with seasonal-proximity guard for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find the annual analogue value A at lookup_date (exact match, then ±14-day nearest, then median fallback).
3. Find the last observation (date L, value V). Compute L_ly = L - 364 days.
4. Find the value E at L_ly in history (exact match, then ±14-day nearest).
5. If E is found and |L_ly - lookup_date| ≤ 42 days and E > 0:
   scale = V / E, clamped to [0.2, 5.0]; forecast = A * scale.
6. Else: forecast = A (raw annual analogue).
7. Clamp forecast to max(0, forecast).

Applicability: Works for both short and long lag regimes. The scaling captures
current epidemic intensity relative to last year at the same calendar point.
The 42-day guard prevents spurious cross-season ratios when the last observation's
last-year-equivalent is far from the lookup date (e.g., long-lag origins where the
last observation is in a different season than the target).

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

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)

    if not found_A:
        # Fallback: median of all history values
        A = float(df["admissions"].median())

    # Step 3: Get last observation
    L = df.iloc[-1]["date"]
    V = float(df.iloc[-1]["admissions"])

    # Step 4: Compute last-year-equivalent of last observation and find its value
    L_ly = L - pd.Timedelta(days=364)
    E, found_E = find_value_at_date(df, L_ly, window_days=14)

    # Step 5: Apply scaling if conditions met
    if found_E and E > 0:
        # Check seasonal proximity guard: L_ly must be within 42 days of lookup_date
        proximity_days = abs((L_ly - lookup_date).days)
        if proximity_days <= 42:
            scale = V / E
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        else:
            forecast = A
    else:
        forecast = A

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```