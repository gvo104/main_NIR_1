#!/usr/bin/env python3
"""
Seasonal-ratio short-lag forecast for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch):
  1. Find the annual analogue for the last observed date: anchor_last = last_observed_date - 364 days.
     Search history for the row closest to anchor_last within ±7 days. If found, let analogue_last = its admissions value.
  2. Find the annual analogue for the target: anchor_target = target_end_date - 364 days.
     Search history for the row closest to anchor_target within ±7 days. If found, let analogue_target = its admissions value.
  3. If both analogues are found and analogue_last > 0: ratio = last_value / analogue_last; forecast = analogue_target * ratio.
  4. Fallback: if either analogue is not found or analogue_last == 0, use median-change momentum (last 5 obs, median of 4 changes added to last value).
  5. Clamp to max(0, forecast).
- If lag_days > 28: use the parent's long-lag annual analogue logic unchanged.
- If history is empty: forecast = 0.0.

Rationale: The year-over-year ratio at a given calendar position is more stable than absolute momentum during flu season. Scaling last year's value by the current ratio captures both the seasonal shape (acceleration toward peak) and the year-to-year intensity difference.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def find_analogue(df, anchor_date, max_days=7):
    """Find the admissions value in df closest to anchor_date within max_days."""
    date_diffs = (df["date"] - anchor_date).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    if mask.any():
        candidates = df[mask]
        closest_idx = (candidates["date"] - anchor_date).abs().idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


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
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: seasonal-ratio
            last_value = float(df["admissions"].iloc[-1])

            # Step 1: Find annual analogue for last observed date
            anchor_last = last_observed_date - pd.Timedelta(days=364)
            analogue_last = find_analogue(df, anchor_last, max_days=7)

            # Step 2: Find annual analogue for target
            anchor_target = target_end_date - pd.Timedelta(days=364)
            analogue_target = find_analogue(df, anchor_target, max_days=7)

            # Step 3: If both found and analogue_last > 0, use ratio
            if (
                analogue_last is not None
                and analogue_target is not None
                and analogue_last > 0
            ):
                ratio = last_value / analogue_last
                forecast = analogue_target * ratio
            else:
                # Step 4: Fallback to median-change momentum
                N = min(5, len(df))
                if N < 2:
                    forecast = last_value
                else:
                    recent = df.iloc[-N:]
                    y = recent["admissions"].values.astype(float)
                    changes = np.diff(y)
                    median_change = float(np.median(changes))
                    forecast = last_value + median_change

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: annual analogue logic (unchanged from parent)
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
