#!/usr/bin/env python3
"""
Long-lag ratio-adjusted annual analogue for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Same as parent - 50/50 blend of seasonal
  ratio prediction and target analogue.
- Long-lag regime (gap_days > 28):
  1. Compute last_obs_date and last_obs from the final history row.
  2. target_analogue_date = target_end_date - 364 days
  3. same_lag_analogue_date = last_obs_date - 364 days
  4. Find nearest row to each analogue date (earlier date on ties), valid if within 28 days.
  5. If both analogues valid and same_lag_admissions > 0:
       prediction = last_obs * target_analogue_admissions / same_lag_analogue_admissions
     Else if target analogue valid:
       prediction = target_analogue_admissions
     Else:
       prediction = 0.0

Applicability: For 161-203-day leads, the last observed week encodes the current
season's scale, while last year's same-lag-to-target ratio encodes seasonal growth.
Scaling the last-year target by the current observation relative to last-year
same-lag should improve long-lag origins when current and prior-year same-lag
levels differ.

Deviation from parent: The parent's long-lag branch uses only the direct annual
analogue (target_end_date - 364 days). This version applies a ratio adjustment
using the current observation relative to last year's same-lag position, which
better captures when the current season's scale differs from last year's.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest(history, target_date):
    """Find the index of the row closest to target_date, choosing earlier date on ties."""
    diffs = (history["date"] - target_date).abs()
    min_diff = diffs.min()
    # Get all rows with minimum diff
    candidates = history[diffs == min_diff]
    # Choose the earlier date on ties
    best_idx = candidates["date"].idxmin()
    return best_idx, min_diff


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    # Keep rows with date <= issue_date
    history = history[history["date"] <= issue_date]
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: ratio-adjusted annual analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            same_lag_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find target analogue
            idx_a, min_diff_a = find_nearest(history, target_analogue_date)
            target_analogue_valid = min_diff_a <= pd.Timedelta(days=28)
            target_analogue_admissions = float(history["admissions"].iloc[idx_a])

            # Find same-lag analogue
            idx_b, min_diff_b = find_nearest(history, same_lag_analogue_date)
            same_lag_analogue_valid = min_diff_b <= pd.Timedelta(days=28)
            same_lag_analogue_admissions = float(history["admissions"].iloc[idx_b])

            if (
                target_analogue_valid
                and same_lag_analogue_valid
                and same_lag_analogue_admissions > 0
            ):
                prediction = (
                    last_obs_admissions
                    * target_analogue_admissions
                    / same_lag_analogue_admissions
                )
            elif target_analogue_valid:
                prediction = target_analogue_admissions
            else:
                prediction = 0.0
        else:
            # Short-lag: blend of seasonal ratio and target analogue (unchanged from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            idx_a, min_diff_a = find_nearest(history, target_analogue_date)
            obs_a_valid = min_diff_a <= pd.Timedelta(days=28)
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            idx_b, min_diff_b = find_nearest(history, last_obs_analogue_date)
            obs_b_valid = min_diff_b <= pd.Timedelta(days=28)
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            # Compute ratio prediction
            if obs_a_valid and obs_b_valid and obs_b_admissions > 0:
                ratio_pred = last_obs_admissions * obs_a_admissions / obs_b_admissions
            else:
                ratio_pred = last_obs_admissions

            # Blend with target analogue if available
            if obs_a_valid and obs_a_admissions > 0:
                prediction = 0.5 * ratio_pred + 0.5 * obs_a_admissions
            else:
                prediction = ratio_pred

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
