#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  - Use multiplicative seasonal ratio adjustment:
    forecast = last_value * (seasonal_target / seasonal_last)
  - seasonal_target: observation closest to (target_end_date - 364 days) within ±14 days
  - seasonal_last: observation closest to (last_observed_date - 364 days) within ±14 days
  - This adjusts persistence for where we are in the seasonal cycle, capturing
    seasonal acceleration/deceleration patterns.
  - Fallback to persistence (last_value) if either seasonal lookup fails or seasonal_last == 0.
- If lag_days > 28 (long-lag branch): use annual analogue logic (same as parent).

Annual analogue fallbacks:
  1. Closest observation within ±7 days of anchor.
  2. Closest observation within ±14 days of anchor.
  3. Median of observations in the same calendar month of the prior year.
  4. Overall median of available history.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.
"""

import json
import os
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: seasonal ratio adjustment
            # Find seasonal_target: closest observation to (target_end_date - 364 days)
            anchor_target = target_end_date - pd.Timedelta(days=364)
            date_diffs_target = (df["date"] - anchor_target).abs()
            mask_target = date_diffs_target <= pd.Timedelta(days=14)

            # Find seasonal_last: closest observation to (last_observed_date - 364 days)
            anchor_last = last_observed_date - pd.Timedelta(days=364)
            date_diffs_last = (df["date"] - anchor_last).abs()
            mask_last = date_diffs_last <= pd.Timedelta(days=14)

            if mask_target.any() and mask_last.any():
                candidates_target = df[mask_target]
                closest_target_idx = (
                    (candidates_target["date"] - anchor_target).abs().idxmin()
                )
                seasonal_target = float(df.loc[closest_target_idx, "admissions"])

                candidates_last = df[mask_last]
                closest_last_idx = (
                    (candidates_last["date"] - anchor_last).abs().idxmin()
                )
                seasonal_last = float(df.loc[closest_last_idx, "admissions"])

                if seasonal_last != 0:
                    ratio = seasonal_target / seasonal_last
                    forecast = last_value * ratio
                else:
                    # Fallback to persistence
                    forecast = last_value
            else:
                # Fallback to persistence if either lookup fails
                forecast = last_value
        else:
            # Long-lag branch: annual analogue logic
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
