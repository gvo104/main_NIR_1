```python
"""
Short-lag shrunken seasonal-ratio blend for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  - L = last observed admissions
  - P = admissions closest to (target_end_date - 364 days) within 7 days
  - S = admissions closest to (last_date - 364 days) within 7 days
  - If P missing: prediction = L (persistence fallback)
  - If S missing or S <= 0: prediction = 0.75*L + 0.25*P
  - Else: r = L/S clipped to [0.25, 4.0], r_s = 1 + 0.25*(r-1),
    seasonal = P * r_s, prediction = 0.75*L + 0.25*seasonal
- For long-lag origins (>28 days): seasonal naive (prior year same week),
  fallback to median.
- Fallback: empty history -> 0.

Applicability: The shrunken ratio captures current-season strength relative to
prior year while limiting variance from full ratio scaling. Expected to be
strongest in late-fall weeks where both calendar anchors (P and S) exist.

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Ties choose the earlier date. Returns (value, found) tuple."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff > pd.Timedelta(days=max_days):
        return None, False
    mask = date_diffs == min_diff
    candidates = df[mask].sort_values("date")
    return float(candidates["admissions"].iloc[0]), True


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: shrunken seasonal-ratio blend
            L = last_value

            # P: closest to target_end_date - 364 days within 7 days
            prior_target = target_end_date - pd.Timedelta(days=364)
            P, found_P = find_nearest_obs(df, prior_target, max_days=7)

            # S: closest to last_date - 364 days within 7 days
            prior_last = last_date - pd.Timedelta(days=364)
            S, found_S = find_nearest_obs(df, prior_last, max_days=7)

            if not found_P or P is None:
                prediction = L
            elif not found_S or S is None or S <= 0:
                prediction = 0.75 * L + 0.25 * P
            else:
                r = L / S
                r = max(0.25, min(4.0, r))
                r_s = 1.0 + 0.25 * (r - 1.0)
                seasonal = P * r_s
                prediction = 0.75 * L + 0.25 * seasonal
        else:
            # Long-lag: seasonal naive (prior year same week)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```