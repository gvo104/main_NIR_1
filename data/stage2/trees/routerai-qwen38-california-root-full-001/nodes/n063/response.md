```python
"""
Long-lag season-to-season ratio with conservative clip for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28):
  - L = last observed admissions
  - P = admissions closest to (target_end_date - 364 days) within 7 days
  - S = admissions closest to (last_date - 364 days) within 7 days
  - If P missing: prediction = L (persistence fallback)
  - If S missing or S <= 0: prediction = 0.75*L + 0.25*P
  - Else: r = L/S clipped to [0.25, 4.0], r_s = 1 + 0.25*(r-1),
    seasonal = P * r_s, prediction = 0.75*L + 0.25*seasonal
- For long-lag origins (lag_days > 28):
  - P = nearest obs to (target_end_date - 364 days) within 7 days (seasonal naive value)
  - S = nearest obs to (last_date - 364 days) within 7 days (prior-year same-period as last obs)
  - If P missing: prediction = median of all admissions
  - If S missing or S <= 0: prediction = P (fall back to seasonal naive)
  - Else: ratio = last_value / S, ratio_clipped = max(0.5, min(2.0, ratio)),
    adjusted = P * ratio_clipped, prediction = 0.7 * P + 0.3 * adjusted
- Fallback: empty history -> 0. Clamp to >= 0 and finite.

Applicability: The season-to-season ratio captures whether the current season is running
stronger or weaker than the prior year, correcting systematic inter-season shifts on
long-lag origins where the last observation is many months before the target.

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
            # Short-lag: shrunken seasonal-ratio blend (unchanged from parent)
            L = last_value

            prior_target = target_end_date - pd.Timedelta(days=364)
            P, found_P = find_nearest_obs(df, prior_target, max_days=7)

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
            # Long-lag: season-to-season ratio with conservative clip
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            P, found_P = find_nearest_obs(df, prior_year_target, max_days=7)

            if not found_P or P is None:
                prediction = float(df["admissions"].median())
            else:
                prior_year_last = last_date - pd.Timedelta(days=364)
                S, found_S = find_nearest_obs(df, prior_year_last, max_days=7)

                if not found_S or S is None or S <= 0:
                    prediction = P
                else:
                    ratio = last_value / S
                    ratio_clipped = max(0.5, min(2.0, ratio))
                    adjusted = P * ratio_clipped
                    prediction = 0.7 * P + 0.3 * adjusted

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