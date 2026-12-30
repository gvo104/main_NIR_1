

```python
"""
Lag-adaptive blend: prior-year target level for long-lag origins.

Mechanism:
1. Load task.json and history.csv.
2. Find d0 (latest observation date) and v0 (its value).
3. Compute lag_days = (target_end_date - d0).days.
4. Compute multi-year seasonal ratios (year offsets 1 and 2):
   - For each year_offset in [1, 2]:
     - T_y = nearest row to (target_end_date - year_offset years)
     - L_y = nearest row to (d0 - year_offset years)
     - If both found and L_y > 0: r_y = T_y / L_y
   - r_avg = mean of valid ratios, clipped to [0.25, 4]
   - ratio_pred = max(0, v0 * r_avg)
5. If lag_days <= 30: prediction = ratio_pred
6. If lag_days > 30 and T_1 found: prediction = 0.5 * ratio_pred + 0.5 * T_1
7. Fallback if T_1 missing but ratio available: prediction = ratio_pred
8. Fallback if neither: prediction = max(0, v0)
9. No history: prediction = 0
10. Ensure finite nonnegative. Write to ./working/prediction.json.

Rationale: For long-lag origins (lag > 30 days), the ratio assumption is less
reliable because seasonal dynamics change over 4-29 weeks. The prior-year
target value (T_1) provides a more stable seasonal anchor. Blending T_1 with
the ratio-scaled value at 50/50 hedges between the two estimates, reducing
sensitivity to either assumption being wrong. For short-lag origins, the
multi-year ratio approach is preserved as it works well.

Deviation from direction: Uses multi-year ratio averaging (from parent) for
the ratio_pred component rather than strictly single-year ratio, as the
parent's multi-year approach demonstrated better performance on short-lag
origins and provides a more stable ratio estimate when both years are
available.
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

    # Compute lag_days
    lag_days = (target_end_date - d0).days

    # Multi-year seasonal ratio averaging
    ratios = []
    t_1_row = None  # Store T_1 for the blend and fallback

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

    # Compute ratio_pred
    ratio_pred = None
    if len(ratios) >= 1:
        r_avg = float(np.mean(ratios))
        r_avg = max(0.25, min(4.0, r_avg))
        ratio_pred = max(0.0, v0 * r_avg)

    # Determine prediction based on lag
    t_1_value = None
    if t_1_row is not None and pd.notna(t_1_row["admissions"]):
        t_1_value = float(t_1_row["admissions"])

    if lag_days <= 30:
        # Short-lag: use ratio approach
        if ratio_pred is not None:
            prediction = ratio_pred
        elif t_1_value is not None:
            prediction = max(0.0, t_1_value)
        else:
            prediction = max(0.0, v0)
    else:
        # Long-lag: blend ratio_pred with T_1
        if ratio_pred is not None and t_1_value is not None:
            prediction = 0.5 * ratio_pred + 0.5 * t_1_value
        elif ratio_pred is not None:
            prediction = ratio_pred
        elif t_1_value is not None:
            prediction = max(0.0, t_1_value)
        else:
            prediction = max(0.0, v0)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```