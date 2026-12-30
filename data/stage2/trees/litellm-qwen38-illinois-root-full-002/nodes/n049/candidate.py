"""
Calendar long-lag anchor with spring level adjustment.

Mechanism:
  - Compute lag_days = (target_end_date - last_observation_date).days.
  - If lag_days <= 28 (short-lag):
      Momentum-adjusted persistence: last_value + 0.3 * (last_value - previous_value)
      if n_rows >= 2, else last_value.
  - If lag_days > 28 (long-lag):
      If n_rows < 53: month-median fallback (target month ± 1 month, else overall median).
      Otherwise:
        1. Compute target_prior = target_end_date - 364 days (52 weeks).
        2. Find anchor:
           - If an observation is within 7 days of target_prior, anchor = that value.
           - Else if observations bracket target_prior within 14 days (one before, one after)
             and day-distance sum > 0, anchor = day-distance linear interpolation.
           - Else: anchor = median of up-to-three nearest observations to target_prior.
        3. Level adjustment:
           - current_ref = last observation.
           - Find closest observation to current_ref.date - 364 days within 10 days.
           - If found and prior_ref.value > 0:
               ratio = current_ref.value / prior_ref.value
               factor = 1 + 0.3*(ratio - 1), clipped to [0.5, 2.0]
               prediction = anchor * factor
           - If current_ref.value == 0 and prior_ref.value > 0: factor = 0.7
           - If prior_ref missing or prior_ref.value == 0: prediction = anchor.

Key differences from parent:
  - Uses 364-day (52-week) alignment instead of 365-day for seasonal anchor,
    which is exact for weekly Saturday-aligned data.
  - Adds a level adjustment factor based on the ratio of the latest available
    observation to its prior-year counterpart, capturing whether the current
    season is stronger or weaker than the prior year.
  - Uses linear interpolation when observations bracket the target prior date,
    instead of falling back to median of 3-nearest.

Applicability:
  - Short-lag origins (lag <= 28 days): momentum tracks the current seasonal ramp.
  - Long-lag origins (lag > 28 days): the 364-day anchor exploits weekly seasonality,
    and the level adjustment captures current-season strength based on the most
    recent available observation relative to its prior-year counterpart.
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
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: momentum-adjusted persistence
            if n_rows >= 2:
                last_value = float(df["admissions"].iloc[-1])
                prev_value = float(df["admissions"].iloc[-2])
                prediction = last_value + 0.3 * (last_value - prev_value)
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: seasonal anchor with level adjustment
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
                # Main mechanism: 364-day seasonal anchor
                target_prior = target_end_date - pd.Timedelta(days=364)

                # Compute absolute date differences to target_prior
                date_diffs = (df["date"] - target_prior).abs()
                closest_idx = date_diffs.idxmin()
                closest_diff = date_diffs[closest_idx]

                if closest_diff <= pd.Timedelta(days=7):
                    # Near-exact anchor: within 7 days, use that single observation
                    anchor = float(df.loc[closest_idx, "admissions"])
                else:
                    # Check if observations bracket target_prior within 14 days
                    before_mask = (df["date"] < target_prior) & (
                        (target_prior - df["date"]) <= pd.Timedelta(days=14)
                    )
                    after_mask = (df["date"] > target_prior) & (
                        (df["date"] - target_prior) <= pd.Timedelta(days=14)
                    )

                    before_indices = df[before_mask].index.tolist()
                    after_indices = df[after_mask].index.tolist()

                    if before_indices and after_indices:
                        # Pick the closest before and closest after
                        before_date_diffs = (
                            target_prior - df.loc[before_indices, "date"]
                        ).dt.days
                        after_date_diffs = (
                            df.loc[after_indices, "date"] - target_prior
                        ).dt.days

                        best_before_pos = int(np.argmin(before_date_diffs.values))
                        best_after_pos = int(np.argmin(after_date_diffs.values))

                        before_idx = before_indices[best_before_pos]
                        after_idx = after_indices[best_after_pos]

                        before_date = df.loc[before_idx, "date"]
                        after_date = df.loc[after_idx, "date"]
                        before_val = float(df.loc[before_idx, "admissions"])
                        after_val = float(df.loc[after_idx, "admissions"])

                        days_before = (target_prior - before_date).days
                        days_after = (after_date - target_prior).days
                        total_days = days_before + days_after

                        if total_days > 0:
                            # Linear interpolation weighted by inverse distance
                            anchor = (
                                days_after * before_val + days_before * after_val
                            ) / total_days
                        else:
                            anchor = (before_val + after_val) / 2.0
                    else:
                        # No bracketing: median of up-to-three nearest
                        n_nearest = min(3, n_rows)
                        nearest_indices = date_diffs.nsmallest(n_nearest).index
                        anchor = float(df.loc[nearest_indices, "admissions"].median())

                # Level adjustment using current ref and its prior-year counterpart
                current_ref_date = last_obs_date
                current_ref_value = float(df["admissions"].iloc[-1])

                # Find closest observation to current_ref_date - 364 days within 10 days
                prior_target = current_ref_date - pd.Timedelta(days=364)
                prior_date_diffs = (df["date"] - prior_target).abs()
                prior_closest_idx = prior_date_diffs.idxmin()
                prior_closest_diff = prior_date_diffs[prior_closest_idx]

                if prior_closest_diff <= pd.Timedelta(days=10):
                    prior_ref_value = float(df.loc[prior_closest_idx, "admissions"])

                    if current_ref_value == 0.0 and prior_ref_value > 0.0:
                        factor = 0.7
                    elif prior_ref_value > 0.0:
                        ratio = current_ref_value / prior_ref_value
                        factor = 1.0 + 0.3 * (ratio - 1.0)
                        factor = float(np.clip(factor, 0.5, 2.0))
                    else:
                        # prior_ref_value == 0: no adjustment
                        factor = 1.0

                    prediction = anchor * factor
                else:
                    # No prior reference found within 10 days: use anchor as-is
                    prediction = anchor

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
