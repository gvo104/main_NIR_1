"""
Capped damped multiplicative seasonal ratio for long-lag origins in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), we compute a multiplicative seasonal ratio:
    ratio = seasonal_adm / ref_adm
  where seasonal_adm is the observation closest to (target_end_date - 364 days)
  and ref_adm is the observation closest to (last_obs_date - 364 days).
  The ratio is capped to [0.5, 2.0] to prevent extreme seasonal swings from
  causing large over- or under-predictions.
  The prediction is: last_obs * (1 + 0.1 * (capped_ratio - 1))
  This anchors the seasonal signal to the recent level via a conservative damping
  factor alpha=0.1 combined with the ratio cap, limiting the adjustment magnitude
  and pulling long-lag predictions closer to the known-good persistence baseline.
- Fallback: if ref_adm is zero or not found, or seasonal_adm is not found,
  use the last observation. If history is empty, use 0.0.

Deviation from parent: The parent used alpha=0.2 with no ratio cap, which allowed
extreme ratios (e.g., 3.39) to produce large adjustments. This version caps the
ratio to [0.5, 2.0] and reduces alpha to 0.1, limiting the maximum adjustment
to +10% of last_obs (when ratio is capped at 2.0) or -50% (when ratio is 0.5).
"""

import json
import os
from datetime import timedelta

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: use last observation
            prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: capped damped multiplicative seasonal ratio
            seasonal_target = target_end_date - timedelta(days=364)
            last_obs_seasonal_ref = last_obs_date - timedelta(days=364)

            # Find closest history row within 7 days of seasonal_target
            date_diffs_seasonal = (df["date"] - seasonal_target).abs()
            min_diff_idx_seasonal = date_diffs_seasonal.idxmin()
            min_diff_days_seasonal = date_diffs_seasonal.loc[min_diff_idx_seasonal].days

            seasonal_adm = None
            if min_diff_days_seasonal <= 7:
                seasonal_adm = float(df["admissions"].iloc[min_diff_idx_seasonal])

            # Find closest history row within 7 days of last_obs_seasonal_ref
            date_diffs_ref = (df["date"] - last_obs_seasonal_ref).abs()
            min_diff_idx_ref = date_diffs_ref.idxmin()
            min_diff_days_ref = date_diffs_ref.loc[min_diff_idx_ref].days

            ref_adm = None
            if min_diff_days_ref <= 7:
                ref_adm = float(df["admissions"].iloc[min_diff_idx_ref])

            # Compute prediction using capped damped multiplicative ratio
            if seasonal_adm is not None and ref_adm is not None and ref_adm > 0:
                ratio = seasonal_adm / ref_adm
                # Cap ratio to [0.5, 2.0]
                capped_ratio = min(2.0, max(0.5, ratio))
                prediction = max(
                    0.0, last_obs_admissions * (1.0 + 0.1 * (capped_ratio - 1.0))
                )
            else:
                # Fallback: use last observation
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
