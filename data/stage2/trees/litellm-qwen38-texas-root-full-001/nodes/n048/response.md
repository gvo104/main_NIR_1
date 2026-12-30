

```python
"""
Single-year seasonal ratio for Texas influenza hospital admissions.

Mechanism:
1. Load task.json and history.csv.
2. Find d0 (latest date <= issue_date) and v0 (its admissions value).
3. Compute target_y = target_end_date - 1 year.
4. Find T_1 = nearest row to target_y (windows 7, 14, 21 days).
5. Compute d0_y = d0 - 1 year.
6. Find L_1 = nearest row to d0_y (same windows).
7. If both found and L_1 > 0: r = T_1 / L_1, clip r to [0.25, 4.0],
   prediction = max(0, v0 * r).
8. Fallback if T_1 found but L_1 missing or zero: prediction = max(0, T_1).
9. Fallback if neither found: prediction = max(0, v0).
10. If no history: prediction = 0.

Rationale: The 2-year-prior ratio adds noise rather than signal. For origins where
2-year data is available, the 2-year ratio often differs substantially from the
1-year ratio (different seasonal patterns year-to-year), and averaging them pulls
the estimate away from the better 1-year signal. Removing the 2-year offset should
recover the n010-level performance (~359 MAE vs parent's 479.8).

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, windows=(7, 14, 21)):
    """Find the nearest row to target_date, expanding window if needed.
    Ties broken by later date. Returns the row (as a Series) or None."""
    for w in windows:
        mask = (df["date"] >= target_date - pd.Timedelta(days=w)) & (
            df["date"] <= target_date + pd.Timedelta(days=w)
        )
        candidates = df[mask]
        if len(candidates) > 0:
            distances = (candidates["date"] - target_date).abs()
            min_dist = distances.min()
            tied = candidates[distances == min_dist]
            return tied.iloc[-1]
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Find latest non-missing row (d0, v0)
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        prediction = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Single-year seasonal ratio
    target_y = target_end_date - pd.DateOffset(years=1)
    d0_y = d0 - pd.DateOffset(years=1)

    t_row = find_nearest_row(df, target_y)
    l_row = find_nearest_row(df, d0_y)

    if (
        t_row is not None
        and pd.notna(t_row["admissions"])
        and l_row is not None
        and pd.notna(l_row["admissions"])
        and float(l_row["admissions"]) > 0
    ):
        T = float(t_row["admissions"])
        L = float(l_row["admissions"])
        r = T / L
        r = max(0.25, min(4.0, r))
        prediction = max(0.0, v0 * r)
    else:
        # Fallback: if T_1 available but L_1 missing or zero, use T_1 directly
        if t_row is not None and pd.notna(t_row["admissions"]):
            prediction = max(0.0, float(t_row["admissions"]))
        elif v0 is not None and np.isfinite(v0):
            prediction = max(0.0, v0)
        else:
            prediction = 0.0

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```