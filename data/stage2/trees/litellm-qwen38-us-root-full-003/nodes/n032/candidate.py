#!/usr/bin/env python3
"""
Recency-Weighted Persistence-Seasonal Blend for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days) within 28-day tolerance.
- Short-lag (gap_days <= 28):
    w_persist = 0.5 + 0.01 * (28 - gap_days)
    prediction = w_persist * last_obs + (1 - w_persist) * analogue
  This gives w_persist = 0.64 for gap=14 (the dominant case with 28 origins),
  and w_persist = 0.5 for gap=28 (matching the parent).
- Long-lag (gap_days > 28): prediction = analogue (unchanged from parent).
- Fallback: if no analogue within 28 days, use last_obs for short-lag and 0.0 for long-lag.
- Clip to nonnegative finite.

Applicability: The parent's equal 50/50 blend (MAE 5423) already outperforms pure
persistence (MAE 6332). However, when the last observation is very recent (gap=14,
which covers 28 of 35 origins), it is highly informative about next week's level.
Shifting the blend weight from 0.5 to 0.64 on persistence reduces reliance on a
year-old seasonal point that may be misaligned due to inter-seasonal variability.

Deviation from parent: Replaces the fixed 0.5/0.5 blend in the short-lag branch with
a recency-weighted formula that increases persistence weight linearly as gap_days
decreases from 28 to 0. The long-lag branch is unchanged from the parent.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Find annual analogue: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        if min_diff_days <= 28:
            analogue_admissions = float(history["admissions"].iloc[idx])
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: recency-weighted blend
            if has_analogue:
                w_persist = 0.5 + 0.01 * (28 - gap_days)
                prediction = (
                    w_persist * last_obs_admissions
                    + (1 - w_persist) * analogue_admissions
                )
            else:
                prediction = last_obs_admissions
        else:
            # Long-lag branch: pure annual analogue
            if has_analogue:
                prediction = analogue_admissions
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
