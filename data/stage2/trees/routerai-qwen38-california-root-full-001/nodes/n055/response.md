```python
"""
Short-lag persistence plus prior-year transition correction.

Mechanism:
1. Read history.csv and task.json. Filter date <= issue_date, sort.
2. If empty, prediction = 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days > 28: use parent long-lag branch (prior-year window mean).
5. If gap_days <= 28:
   a. base = last observation value (persistence).
   b. target_cand = target_end_date - 364 days
   c. last_cand = last_obs_date - 364 days
   d. For each candidate, find nearest history date within 14 days
      (ties to earlier date); if none, widen to 28 days; if still none,
      fallback to base (skip correction).
   e. If both found: delta = target_value - last_value
   f. adjustment = 0.25 * delta
   g. cap = 0.25 * base if base > 0 else 5.0
   h. Clip adjustment to [-cap, cap]
   i. prediction = base + adjustment
   j. If any value is NaN, skip correction and use base.
6. Clamp to [0, inf). Write {"prediction": value} to ./working/prediction.json.

Rationale:
On short-lag origins, pure persistence ignores the historical seasonal
transition from the last-observation week to the target week. By looking
at what happened in the prior year between the same two calendar positions,
we can add a small clipped correction that captures rising/falling trends
during winter season transitions. The correction is capped at 25% of the
base to avoid over-correction.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09
- gap_days = 14 <= 28, short-lag branch
- base = 142
- target_cand = 2023-11-25, found 459
- last_cand = 2023-11-11, found 231
- delta = 228, adjustment = 0.25*228 = 57
- cap = 0.25*142 = 35.5, clipped adjustment = 35.5
- prediction = 142 + 35.5 = 177.5
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, max_days=14):
    """Find the admission value of the observation closest to target_date
    within max_days. Ties broken to earlier date. Returns float or None."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    candidates = df[mask]
    cand_diffs = (candidates["date"] - target_date).abs()
    min_diff = cand_diffs.min()
    tied = candidates[cand_diffs == min_diff]
    # Ties to earlier date
    best_row = tied.iloc[tied["date"].argmin()]
    val = float(best_row["admissions"])
    if not np.isfinite(val):
        return None
    return val


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= issue_date].sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            base = float(df["admissions"].iloc[-1])

            if not np.isfinite(base) or base < 0:
                prediction = 0.0
            else:
                target_cand = target_end_date - pd.Timedelta(days=364)
                last_cand = last_obs_date - pd.Timedelta(days=364)

                target_val = find_nearest_value(df, target_cand, max_days=14)
                if target_val is None:
                    target_val = find_nearest_value(df, target_cand, max_days=28)

                last_val = find_nearest_value(df, last_cand, max_days=14)
                if last_val is None:
                    last_val = find_nearest_value(df, last_cand, max_days=28)

                if target_val is not None and last_val is not None:
                    delta = target_val - last_val
                    adjustment = 0.25 * delta
                    cap = 0.25 * base if base > 0 else 5.0
                    adjustment = float(np.clip(adjustment, -cap, cap))
                    prediction = base + adjustment
                else:
                    prediction = base
        else:
            # Long-lag: prior-year window mean (parent branch)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].median())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```