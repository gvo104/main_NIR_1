"""
Seasonally scaled short-lag momentum for weekly Illinois influenza hospital admissions.

Mechanism:
  - Compute lag_days = (target_end_date - last_observation_date).days.
  - If lag_days <= 28 (short-lag):
      1. Compute parent_short = last + 0.3*(last - prev) if n_rows >= 2, else last.
      2. Compute d_last = last_obs_date - 364 days, d_target = target_end_date - 364 days.
      3. Find closest observation to d_last within 10 days (by calendar date).
      4. Find closest observation to d_target within 10 days (by calendar date).
      5. If both found and prior_last_value > 0:
           growth = clip(prior_target_value / prior_last_value, 0.5, 2.0)
           scaled = last_value * growth
           prediction = 0.5 * parent_short + 0.5 * scaled
         Else: prediction = parent_short
  - If lag_days > 28 (long-lag): use parent's near-exact seasonal anchor logic unchanged.
  - If history is empty: predict 0.

Key improvement over parent:
  For short-lag origins where the target is 1-4 weeks beyond the last observation,
  one-step momentum can understate the target when the flu season is ramping.
  The seasonal growth signal (ratio of prior-year values over the same interval)
  captures the typical seasonal acceleration and is blended 50/50 with momentum.

Applicability:
  - Short-lag origins (lag <= 28 days): blends momentum with seasonal growth ratio.
  - Long-lag origins (lag > 28 days): near-exact seasonal anchor (unchanged from parent).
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
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: momentum-adjusted persistence
            if n_rows >= 2:
                prev_value = float(df["admissions"].iloc[-2])
                parent_short = last_value + 0.3 * (last_value - prev_value)
            else:
                parent_short = last_value

            # Seasonal growth signal using 364-day (52-week) alignment
            d_last = last_obs_date - pd.Timedelta(days=364)
            d_target = target_end_date - pd.Timedelta(days=364)

            # Find closest observation to d_last within 10 days
            date_diffs_last = (df["date"] - d_last).abs()
            min_diff_last = date_diffs_last.min()
            prior_last_value = None
            if min_diff_last <= pd.Timedelta(days=10):
                prior_last_idx = date_diffs_last.idxmin()
                prior_last_value = float(df["admissions"].iloc[prior_last_idx])

            # Find closest observation to d_target within 10 days
            date_diffs_target = (df["date"] - d_target).abs()
            min_diff_target = date_diffs_target.min()
            prior_target_value = None
            if min_diff_target <= pd.Timedelta(days=10):
                prior_target_idx = date_diffs_target.idxmin()
                prior_target_value = float(df["admissions"].iloc[prior_target_idx])

            # Blend if both prior observations exist and denominator is positive
            if (
                prior_last_value is not None
                and prior_target_value is not None
                and prior_last_value > 0
            ):
                growth = np.clip(prior_target_value / prior_last_value, 0.5, 2.0)
                scaled = last_value * growth
                prediction = 0.5 * parent_short + 0.5 * scaled
            else:
                prediction = parent_short
        else:
            # Long-lag: seasonal anchor (unchanged from parent)
            if n_rows < 53:
                # Fallback: median of observations in target month ± 1 month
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
                # Main mechanism: near-exact seasonal anchor
                target_minus_1yr = target_end_date - pd.Timedelta(days=365)

                # Compute absolute date differences to the 1-year-prior target
                date_diffs = (df["date"] - target_minus_1yr).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=7):
                    # Near-exact anchor: within 7 days, use that single observation
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No observation within 7 days: median of up-to-three nearest
                    n_nearest = min(3, n_rows)
                    nearest_indices = date_diffs.nsmallest(n_nearest).index
                    prediction = float(df.loc[nearest_indices, "admissions"].median())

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
