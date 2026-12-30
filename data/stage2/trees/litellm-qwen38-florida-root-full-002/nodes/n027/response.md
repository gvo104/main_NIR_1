

```python
"""
Lag-adaptive persistence-analogue blend for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. Persistence P = last observation value
3. Scaled analogue S:
   a. lookup_date = target_end_date - 364 days
   b. Find A at lookup_date (exact, ±14-day nearest, median fallback)
   c. Find E at (last_obs_date - 364) with ±14-day window
   d. If E > 0 and |d1_ly - lookup_date| <= 42: S = A * clamp(last_obs/E, 0.2, 5.0)
   e. Else: S = A
4. w = min(1.0, lag_days / 56.0)
5. forecast = (1 - w) * P + w * S
6. Clamp to max(0, forecast)

Rationale: For short-lag origins (14 days, 28 of 35), the most recent observation
carries strong level information that the pure seasonal analogue discards. Blending
persistence with the scaled analogue, weighted by lag distance (w = min(1, lag/56)),
should improve MAE on the dominant short-lag subset while preserving the analogue
for long-lag origins where persistence is stale.
"""

import json
import os
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns (value, found) where found is True if a match was found
    within window_days of target_date.
    """
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"]), True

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
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 3a: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 3b: Find annual analogue A
    A, found_A = find_value_at_date(df, lookup_date, window_days=14)
    if not found_A:
        if len(df) > 0:
            A = float(df["admissions"].median())
        else:
            A = 0.0

    # Fallback: if no observations at all
    if len(df) == 0:
        forecast = A
    else:
        # Step 2: Persistence
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        P = last_obs_val

        # Step 1: lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Step 3c: Find E at (last_obs_date - 364)
        d1_ly = last_obs_date - pd.Timedelta(days=364)
        E, found_E = find_value_at_date(df, d1_ly, window_days=14)

        # Step 3d-e: Compute S
        if found_E and E > 0:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days <= 42:
                ratio = last_obs_val / E
                ratio = max(0.2, min(5.0, ratio))
                S = A * ratio
            else:
                S = A
        else:
            S = A

        # Step 4: Lag-adaptive weight
        w = min(1.0, lag_days / 56.0)

        # Step 5: Blend
        forecast = (1.0 - w) * P + w * S

    # Step 6: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```