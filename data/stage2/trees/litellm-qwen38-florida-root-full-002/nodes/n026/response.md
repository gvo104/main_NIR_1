

```python
"""
Median YoY ratio scaling for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find the annual analogue value A at lookup_date (exact match, then ±14-day nearest, then median fallback).
3. For the last 3 observations (d1 most recent, d2, d3 oldest), compute each one's
   last-year-equivalent date di_ly = di - 364 days.
4. For each di_ly, find value Ei in history using ±14-day window.
5. For each i where Ei is found and Ei > 0, compute ratio_i = vi / Ei.
6. Seasonal-proximity guard: if d1_ly is >42 days from lookup_date, forecast = A.
7. Otherwise:
   - If >= 2 ratios available: scale = median(ratios)
   - If 1 ratio: scale = that ratio
   - If 0 ratios: forecast = A
8. Clamp scale to [0.2, 5.0].
9. forecast = max(0, A * scale).

Deviation from parent: Replaces the recency-weighted mean (weights 0.5/0.3/0.2) with the
median of available ratios. The median is more robust to a single extreme ratio caused by
an anomalous recent observation, reducing MAE on origins where one of the last 3 observations
is an outlier relative to its seasonal position.

Applicability: Most beneficial when the most recent 1-2 observations spike or dip relative
to their seasonal position, where the weighted mean would be pulled toward the outlier.
"""

import json
import os
import numpy as np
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

    # Step 3-7: Multi-observation median ratio scaling
    n = len(df)
    if n < 1:
        forecast = A
    else:
        # Get last up to 3 observations (ascending date order)
        last_obs = df.tail(3).reset_index(drop=True)
        k = len(last_obs)  # 1, 2, or 3

        ratios = []
        d1_ly = None

        for i in range(k):
            obs_date = last_obs.iloc[i]["date"]
            obs_val = float(last_obs.iloc[i]["admissions"])
            obs_ly = obs_date - pd.Timedelta(days=364)

            # Find Ei at obs_ly
            Ei, found_Ei = find_value_at_date(df, obs_ly, window_days=14)

            if found_Ei and Ei > 0:
                ratio = obs_val / Ei
                ratios.append(ratio)

            # Track d1_ly (most recent observation's ly date)
            if i == k - 1:
                d1_ly = obs_ly

        # Step 6: Seasonal-proximity guard
        if d1_ly is not None:
            proximity_days = abs((d1_ly - lookup_date).days)
            if proximity_days > 42:
                forecast = A
            else:
                # Step 7: Apply scaling using median
                if len(ratios) >= 2:
                    scale = float(np.median(ratios))
                    scale = max(0.2, min(5.0, scale))
                    forecast = A * scale
                elif len(ratios) == 1:
                    scale = ratios[0]
                    scale = max(0.2, min(5.0, scale))
                    forecast = A * scale
                else:
                    forecast = A
        else:
            forecast = A

    # Clamp to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```