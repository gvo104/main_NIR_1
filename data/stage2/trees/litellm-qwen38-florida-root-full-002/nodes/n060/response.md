

```python
"""
Single-observation seasonal scale for short-lag origins in weekly Florida influenza hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv.
2. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
3. Find annual analogue A at lookup_date (exact match, then ±14-day nearest, then median fallback).
4. Determine lag: lag_diff = (target_end_date - last_obs_date).days.
5. For short-lag (lag_diff <= 42):
   a. Take the most recent observation (d2, v2).
   b. Compute d2_ly = d2 - 364.
   c. Find E2 at d2_ly using find_value_at_date (exact, ±14-day nearest).
   d. If E2 found and E2 > 0: scale = v2 / E2, clamped to [0.2, 5.0]; forecast = A * scale.
   e. If E2 not found or E2 == 0: forecast = A.
6. For long-lag (lag_diff > 42): forecast = A (no adjustment).
7. Clamp to max(0, forecast).
8. Fallback: if history < 4 rows, use median as A and skip scaling.

Applicability: Using only the most recent observation captures the instantaneous
intensity ratio more accurately than averaging, especially during seasonal
transitions when the most recent week spikes relative to the prior week.
This reverts the parent's 2-observation smoothing which introduced bias
during rapid seasonal changes.

Deviation from parent: The parent averaged the last 2 observations and their
year-ago equivalents to compute the scale factor. This implementation uses only
the most recent observation, which better captures the current seasonal intensity.
The lag classification fix (using target_end_date - L instead of L - lookup_date)
is preserved from the parent.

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
    if len(df) < 4:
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

    # Step 3: Get last observation date
    L = df.iloc[-1]["date"]

    # Step 4: Determine lag (gap between last observation and target)
    lag_diff = (target_end_date - L).days

    if lag_diff <= 42:
        # Short-lag: single-observation scale using most recent observation
        d2 = df.iloc[-1]["date"]
        v2 = float(df.iloc[-1]["admissions"])

        # Compute last-year-equivalent date
        d2_ly = d2 - pd.Timedelta(days=364)

        # Find E2 at d2_ly
        E2, found_E2 = find_value_at_date(df, d2_ly, window_days=14)

        if found_E2 and E2 > 0:
            scale = v2 / E2
            scale = max(0.2, min(5.0, scale))
            forecast = A * scale
        else:
            forecast = A
    else:
        # Long-lag: no adjustment, use raw annual analogue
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