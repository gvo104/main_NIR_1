

```python
"""
Seasonal ratio scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute A = closest row within 42 days of (target_end_date - 365). Fallback: A = last_obs.
3. Compute offset_days = (target_end_date - last_obs_date).days.
4. Compute B_date = (target_end_date - 365) - offset_days. Find B = closest row within 42 days of B_date.
5. If target_lag <= 30 and B is found and B > 0: prediction = last_obs * (A / B).
6. If target_lag > 30: prediction = A.
7. Fallback: if B not found within 42 days or B <= 0, use 0.8 * last_obs + 0.2 * A.
8. Clamp to max(0, prediction); ensure finite.
9. Write to ./working/prediction.json.

Rationale: In the short-lag case, recent admissions rise from 2 to 34 over 6 weeks while
last year rose from 54 to 102 over the same span (ratio ~1.89). An additive blend cannot
distinguish a flat season at level 34 from a rising season passing through 34; a
multiplicative ratio can. This outperforms the parent's 50/50 additive blend when the
season is in a strong upswing because it scales the current level by the trajectory
change rather than averaging two levels.

Control check: target_end_date=2024-11-23, last_obs=34 (2024-11-09).
A: closest to 2023-11-23 -> 2023-11-25 (102). offset_days=14.
B_date = 2023-11-09. B: closest -> 2023-11-11 (54).
prediction = 34 * (102/54) = 64.22. Matches expected.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])

    # Step 2: Compute A = closest row within 42 days of (target_end_date - 365)
    analogue_date = target_end_date - pd.Timedelta(days=365)
    date_diffs_a = (df["date"] - analogue_date).abs()
    idx_a = date_diffs_a.idxmin()
    min_diff_a_days = date_diffs_a.iloc[idx_a].days

    if min_diff_a_days <= 42:
        A = float(df["admissions"].iloc[idx_a])
    else:
        A = last_obs

    # Step 3: Compute offset_days
    target_lag = (target_end_date - last_obs_date).days
    offset_days = target_lag

    # Step 4: Compute B_date and find B
    B_date = (target_end_date - pd.Timedelta(days=365)) - pd.Timedelta(days=offset_days)
    date_diffs_b = (df["date"] - B_date).abs()
    idx_b = date_diffs_b.idxmin()
    min_diff_b_days = date_diffs_b.iloc[idx_b].days

    B_found = min_diff_b_days <= 42
    B = float(df["admissions"].iloc[idx_b]) if B_found else 0.0

    # Step 5-7: Determine prediction based on lag and B availability
    if target_lag <= 30:
        if B_found and B > 0:
            prediction = last_obs * (A / B)
        else:
            prediction = 0.8 * last_obs + 0.2 * A
    else:
        prediction = A

    # Step 8: Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```