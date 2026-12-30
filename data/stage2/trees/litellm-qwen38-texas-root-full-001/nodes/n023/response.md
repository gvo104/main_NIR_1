

```python
"""
Multi-year seasonal ratio averaging for Texas influenza hospital admissions.

Mechanism: For each year_offset in [1, 2]:
- Compute target_y = target_end_date - year_offset years
- Compute d0_y = d0 - year_offset years
- Find T_y = nearest row to target_y (windows 7, 14, 21)
- Find L_y = nearest row to d0_y (same windows)
- If both found and L_y > 0, compute r_y = T_y / L_y

Collect all valid r_y values. If count >= 1: r_avg = mean of valid r_y values.
Clip r_avg to [0.25, 4]. prediction = max(0, v0 * r_avg).

Fallbacks: if no valid ratio from any year, fall back to parent's single-year logic
(use T_1 directly if available, else v0, else 0). If no history, predict 0.

Rationale: Averaging ratios from up to 2 prior years provides a more robust
estimate of the year-over-year seasonal shape, reducing the impact of any
single year's atypical pattern. This is especially beneficial on long-lag
origins where the ratio is large and a single year's noise is amplified by the level.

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

    # Multi-year seasonal ratio averaging
    ratios = []
    t_1_row = None  # Store T_1 for fallback

    for year_offset in [1, 2]:
        target_y = target_end_date - pd.DateOffset(years=year_offset)
        d0_y = d0 - pd.DateOffset(years=year_offset)

        t_row = find_nearest_row(df, target_y)
        l_row = find_nearest_row(df, d0_y)

        if year_offset == 1:
            t_1_row = t_row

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
            ratios.append(r)

    if len(ratios) >= 1:
        r_avg = float(np.mean(ratios))
        r_avg = max(0.25, min(4.0, r_avg))
        prediction = max(0.0, v0 * r_avg)
    else:
        # Fallback: if T_1 available but L_1 missing, use T_1 directly
        if t_1_row is not None and pd.notna(t_1_row["admissions"]):
            prediction = max(0.0, float(t_1_row["admissions"]))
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