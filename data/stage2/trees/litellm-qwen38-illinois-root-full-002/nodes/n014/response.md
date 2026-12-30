

```python
"""
Analogue with year-over-year ratio correction for weekly Illinois influenza hospital admissions.

Mechanism:
1. Compute analogue_date = target_end_date - 365 days.
2. Find the closest row in history to analogue_date (within 42 days); call its value A.
3. Compute target_lag = (target_end_date - last_obs_date).days.
4. If target_lag <= 56: find the last observation's own analogue (last_obs_date - 365, closest row within 42 days); call its value B.
5. If B > 0: ratio = last_obs_value / B; clamp ratio to [0.2, 5.0]; prediction = A * ratio.
6. If B == 0 or no valid analogue for the last observation: prediction = A (raw analogue).
7. If target_lag > 56: prediction = A (no ratio correction; the last observation is in a different season).
8. Fallback: if no analogue A exists within 42 days, use the last observation value.
9. Clamp to max(0, prediction); ensure finite.

Rationale: When the current flu season's intensity differs from last year's, the raw analogue
is systematically biased. Scaling the target's analogue by the ratio of the most recent
observation to its own analogue corrects for this drift. This is expected to reduce MAE
primarily on the short-lag origins where the last observation shares the target's season position.

Control check (sample n014):
- target_end_date = 2024-11-23, last_obs = 2024-11-09 (34 admissions)
- target_lag = 14 days <= 56
- A: analogue_date = 2023-11-23, closest is 2023-11-25 (102), diff=2 days
- B: last_obs analogue = 2023-11-09, closest is 2023-11-11 (54), diff=2 days
- ratio = 34/54 ≈ 0.63, prediction = 102 * 0.63 ≈ 64.2
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 2: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Step 8: Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 3: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Step 4: Find last observation's own analogue
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)

            if B is not None and B > 0:
                # Step 5: Apply ratio correction
                ratio = last_obs_value / B
                ratio = np.clip(ratio, 0.2, 5.0)
                prediction = A * ratio
            else:
                # Step 6: B == 0 or no valid analogue for last obs
                prediction = A
        else:
            # Step 7: target_lag > 56, no ratio correction
            prediction = A

    # Step 9: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```