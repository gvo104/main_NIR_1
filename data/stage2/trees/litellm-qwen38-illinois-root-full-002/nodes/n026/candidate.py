"""
Seasonally-scaled persistence (ratio method) for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute target_lag_days = (target_end_date - last_obs_date).days.
  - If target_lag_days <= 14 (short-lag, ~28/35 origins):
    (1) Compute target_minus_1yr = target_end_date - 365 days.
    (2) Find the observation in history closest to (last_obs_date - 365 days) within ±10 days;
        call its value ly_same.
    (3) Find the observation closest to target_minus_1yr within ±10 days; call its value ly_target.
    (4) If ly_same > 0 and ly_target is found and n_rows >= 53:
         prediction = last_obs * (ly_target / ly_same)
    (5) Fallback: if ly_same is 0, not found, or n_rows < 53, use pure persistence (last_obs).
  - If target_lag_days > 14 (long-lag, ~7/35 origins):
    Seasonal analogue logic from parent:
    - If n_rows < 53: median of observations in same calendar month ±1.
    - Otherwise: find observation closest to (target_end_date - 365 days) within ±14 days;
      if found use its value, else mean of 3 nearest.
  - Clip to [0, inf]. Fallback to 0.0 if history is empty.

Applicability:
  - The ratio method captures the epidemic's expected growth or decline shape by projecting
    the last observation along last year's seasonal trajectory. When the epidemic is in a
    trend phase (growth or decline), the ratio of last-year target to last-year same-position
    encodes the expected directional change, reducing MAE compared to flat persistence.

Deviation from parent:
  - Replaces pure persistence (last_obs) in the short-lag branch with the seasonally-scaled
    ratio method, which projects the last observation along last year's seasonal shape.
  - The long-lag branch is unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 14:
            # Seasonally-scaled persistence (ratio method)
            target_minus_1yr = target_end_date - pd.Timedelta(days=365)
            last_obs_minus_1yr = last_obs_date - pd.Timedelta(days=365)

            # Find observation closest to (last_obs_date - 365 days) within ±10 days
            date_diffs_same = (df["date"] - last_obs_minus_1yr).abs()
            closest_same_idx = date_diffs_same.idxmin()
            closest_same_diff = date_diffs_same[closest_same_idx]

            ly_same = None
            if closest_same_diff <= pd.Timedelta(days=10):
                ly_same = float(df.loc[closest_same_idx, "admissions"])

            # Find observation closest to target_minus_1yr within ±10 days
            date_diffs_target = (df["date"] - target_minus_1yr).abs()
            closest_target_idx = date_diffs_target.idxmin()
            closest_target_diff = date_diffs_target[closest_target_idx]

            ly_target = None
            if closest_target_diff <= pd.Timedelta(days=10):
                ly_target = float(df.loc[closest_target_idx, "admissions"])

            # Apply ratio method or fallback to persistence
            if (
                ly_same is not None
                and ly_same > 0
                and ly_target is not None
                and n_rows >= 53
            ):
                prediction = last_obs * (ly_target / ly_same)
            else:
                prediction = last_obs
        else:
            # Long-lag: seasonal analogue (unchanged from parent)
            if n_rows < 53:
                target_month = target_end_date.month
                months_in_range = {
                    ((target_month - 1) % 12) + 1,
                    target_month,
                    ((target_month + 1) % 12) + 1,
                }
                mask = df["date"].dt.month.isin(months_in_range)
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=14):
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
