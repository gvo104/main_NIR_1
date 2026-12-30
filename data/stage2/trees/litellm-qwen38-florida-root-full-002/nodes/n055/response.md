

```python
"""
Long-lag shrunk cross-season intensity ratio for weekly Florida influenza hospital admissions.

Mechanism:
1. Compute lookup_date = target_end_date - 364 days (52 weeks, preserves Saturday).
2. Find A = value at lookup_date (exact match, then ±14-day nearest with ties to earlier date,
   else median of all admissions as fallback).
3. Let (v, d) = last observation and lag = (target_end_date - d).days.
4. If lag <= 42 (short-lag branch):
   - e = find(d - 364 days)
   - if e found and e > 0: pred = A * clamp(v/e, 0.2, 5.0)
   - else: pred = A
5. If lag > 42 (long-lag branch):
   - e = find(d - 364 days)
   - if e found and e > 0:
     - raw = v / e
     - scale = 0.5 + 0.5 * raw   (shrunk 50/50 blend toward neutral 1.0)
     - scale = clamp(scale, 0.5, 2.0)
     - pred = A * scale
   - else: pred = A
6. Clamp to nonnegative and finite, write JSON.

Deviation from parent: The parent discards all ratio information when the last observation's
year-ago equivalent is >42 days from the lookup date (its proximity guard). This implementation
retains a shrunk version of the cross-season ratio for long-lag origins, blending the raw ratio
with the neutral value 1.0 at 50/50 and clamping to [0.5, 2.0]. This captures systematic level
shifts between seasons (e.g., a season running ~2x higher than last year) without overreacting
to single-observation noise. The short-lag branch is simpler than the parent (uses only the last
observation rather than a median of 3 ratios) to keep the mechanism focused on the long-lag
improvement hypothesis.
"""

import json
import os
import numpy as np
import pandas as pd


def find_value_at_date(df, target_date, window_days=14):
    """Find the admissions value at target_date in df.

    Returns the value if found (exact match, or nearest within window_days
    with ties broken toward the earlier date), else None.
    """
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # ±window_days nearest, ties to earlier date
    lower = target_date - pd.Timedelta(days=window_days)
    upper = target_date + pd.Timedelta(days=window_days)
    mask = (df["date"] >= lower) & (df["date"] <= upper)
    candidates = df[mask].copy()

    if len(candidates) > 0:
        candidates["distance"] = (candidates["date"] - target_date).abs()
        # Sort by distance ascending, then by date ascending (earlier first for ties)
        candidates = candidates.sort_values(["distance", "date"])
        return float(candidates.iloc[0]["admissions"])

    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # If no rows, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 1: Compute lookup date (52 weeks before target)
    lookup_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find annual analogue A
    A = find_value_at_date(df, lookup_date, window_days=14)
    if A is None:
        A = float(df["admissions"].median())

    # Step 3: Get last observation and compute lag
    v = float(df.iloc[-1]["admissions"])
    d = df.iloc[-1]["date"]
    lag = (target_end_date - d).days

    # Find the year-ago equivalent of the last observation
    e = find_value_at_date(df, d - pd.Timedelta(days=364), window_days=14)

    # Step 4/5: Apply scaling based on lag
    if lag <= 42:
        # Short-lag branch: full ratio with wider clamp
        if e is not None and e > 0:
            scale = v / e
            scale = max(0.2, min(5.0, scale))
            pred = A * scale
        else:
            pred = A
    else:
        # Long-lag branch: shrunk ratio blended toward 1.0
        if e is not None and e > 0:
            raw = v / e
            scale = 0.5 + 0.5 * raw
            scale = max(0.5, min(2.0, scale))
            pred = A * scale
        else:
            pred = A

    # Clamp to nonnegative and finite
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```