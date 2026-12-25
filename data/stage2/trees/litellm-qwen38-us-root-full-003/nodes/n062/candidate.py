#!/usr/bin/env python3
"""
Ratio-only short-lag seasonal forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28):
  1. Compute last_obs_date and last_obs from the final history row.
  2. Find obs_a = closest row to (target_end_date - 364 days), valid if within 28 days.
  3. Find obs_b = closest row to (last_obs_date - 364 days), valid if within 28 days.
  4. If both are valid and obs_b > 0: prediction = last_obs * obs_a / obs_b
     Otherwise: prediction = last_obs

- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions (if within 28 days, else 0.0)

Deviation from parent (n030): The parent blends the ratio prediction 50/50 with
the target analogue (obs_a). This version removes the blend entirely, using only
the ratio prediction. Ancestor n014 (ratio-only) achieved MAE 4946.14 vs the
parent's 5931.57, indicating the fixed blend reduced overall performance.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = (
        history[history["date"] <= issue_date]
        .sort_values("date")
        .reset_index(drop=True)
    )

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: ratio-only (no blend with obs_a)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            min_diff_a = diffs_a.iloc[idx_a]
            obs_a_valid = min_diff_a <= pd.Timedelta(days=28)
            obs_a = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            min_diff_b = diffs_b.iloc[idx_b]
            obs_b_valid = min_diff_b <= pd.Timedelta(days=28)
            obs_b = float(history["admissions"].iloc[idx_b])

            # Ratio prediction (no blend)
            if obs_a_valid and obs_b_valid and obs_b > 0:
                prediction = last_obs * obs_a / obs_b
            else:
                prediction = last_obs

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
