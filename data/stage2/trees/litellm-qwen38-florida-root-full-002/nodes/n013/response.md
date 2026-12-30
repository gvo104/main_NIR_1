

```python
"""
Season-intensity ratio adjustment for long-lag origins in weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine if this is a long-lag origin: let L = last observation date.
   If (L - lookup_date).days > 42, proceed with season-intensity adjustment;
   otherwise use parent logic (scaled seasonal analogue with proximity guard).
5. For long-lag origins:
   a. Take the last 4 observations (c1..c4, v1..v4).
   b. Compute last-year-equivalent dates: ci_ly = ci - 364 days.
   c. For each ci_ly, find value Ei in history (exact, ±14-day nearest).
   d. If at least 3 of 4 Ei are found and all found Ei > 0:
      season_ratio = mean(v1..v4) / mean(found_Ei), clamped to [0.5, 2.0].
      forecast = A * season_ratio.
   e. Else: forecast = A (raw annual analogue).
6. For short-lag origins (parent logic):
   a. L_ly = L - 364 days. Find E at L_ly (exact, ±14-day nearest).
   b. If E found, E > 0, and |L_ly - lookup_date| <= 42:
      scale = V / E, clamped to [0.2, 5.0]; forecast = A * scale.
   c. Else: forecast = A.
7. Clamp forecast to max(0, forecast).
8. Fallback: if history has fewer than 8 rows, use median of all values as A and skip adjustment.

Applicability: The season-intensity adjustment captures year-over-year epidemic strength
differences for long-lag origins where the parent's proximity guard would discard the
scaling entirely. The clamped ratio hedges between underforecasting (stronger current
season) and overforecasting (weaker current season).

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

    # Step 4: Determine long-lag vs short-lag
    lag_diff = (L - lookup_date).days

    if lag_diff > 42:
        # Long-lag: season-intensity adjustment
        # Step 5a: Last 4 observations
        last4 = df.iloc[-4:]
        c_dates = last4["date"].tolist()
        v_vals = last4["admissions"].tolist()

        # Step 5b: Last-year-equivalent dates
        ci_ly_dates = [d - pd.Timedelta(days=364) for d in c_dates]

        # Step 5c: Find Ei for each ci_ly
        found_count = 0
        has_zero = False
        found_E = []
        for ci_ly in ci_ly_dates:
            E_val, found = find_value_at_date(df, ci_ly, window_days=14)
            if found:
                found_count += 1
                if E_val == 0:
                    has_zero = True
                else:
                    found_E.append(E_val)

        # Step 5d/e
        if found_count >= 3 and not has_zero:
            mean_v = sum(v_vals) / len(v_vals)
            mean_E = sum(found_E) / len(found_E)
            season_ratio = mean_v / mean_E
            season_ratio = max(0.5, min(2.0, season_ratio))
            forecast = A * season_ratio
        else:
            forecast = A
    else:
        # Short-lag: parent logic (scaled seasonal analogue with proximity guard)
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

    # Step 7: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```