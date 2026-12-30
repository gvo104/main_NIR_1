

```python
"""
Damped seasonal ratio for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute A = closest row within 42 days of (target_end_date - 365). Fallback: A = last_obs.
3. Compute target_lag = (target_end_date - last_obs_date).days.
4. Compute B_date = (target_end_date - 365) - target_lag. Find B = closest row within 42 days of B_date.
5. If target_lag <= 30 and B_found and B > 0: prediction = last_obs * (0.6 + 0.4 * A / B).
6. If target_lag > 30: prediction = A (analogue).
7. Fallback (B not found or B <= 0): prediction = last_obs (pure persistence).
8. Clamp to max(0, prediction); if not finite, set to 0.
9. Write to ./working/prediction.json.

Rationale: The persistence baseline (MAE 275.23) outperforms the parent's pure ratio
(MAE 283.61), indicating the multiplicative ratio introduces more error than signal
on average. A convex combination (60% persistence + 40% ratio) should land closer to
the persistence baseline while retaining some of the ratio's signal. In the fallback
case, pure persistence is used instead of the parent's 0.8/0.2 blend, since persistence
alone is the stronger baseline.

Control check: target_end_date=2024-11-23, last_obs=34 (2024-11-09).
A: closest to 2023-11-23 -> 2023-11-25 (102). target_lag=14.
B_date = 2023-11-09. B: closest -> 2023-11-11 (54).
prediction = 34 * (0.6 + 0.4 * 102/54) = 34 * (0.6 + 0.7556) = 34 * 1.3556 = 46.09.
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

    # Step 3: Compute target_lag
    target_lag = (target_end_date - last_obs_date).days

    # Step 4: Compute B_date and find B
    B_date = (target_end_date - pd.Timedelta(days=365)) - pd.Timedelta(days=target_lag)
    date_diffs_b = (df["date"] - B_date).abs()
    idx_b = date_diffs_b.idxmin()
    min_diff_b_days = date_diffs_b.iloc[idx_b].days

    B_found = min_diff_b_days <= 42
    B = float(df["admissions"].iloc[idx_b]) if B_found else 0.0

    # Step 5-7: Determine prediction based on lag and B availability
    if target_lag <= 30:
        if B_found and B > 0:
            prediction = last_obs * (0.6 + 0.4 * A / B)
        else:
            prediction = last_obs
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