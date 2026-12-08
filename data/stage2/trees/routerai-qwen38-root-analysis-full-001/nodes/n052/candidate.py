#!/usr/bin/env python3
"""
Short-lag blended seasonal-ratio analogue for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14):
  1. persist = last observed admissions.
  2. Locate target_analogue: row closest to target_end_date - 364 days within 7 days.
  3. Locate recent_analogue: row closest to last_date - 364 days within 7 days.
  4. If both exist and recent_analogue > 0:
       R = clip(persist / recent_analogue, 0.5, 2.0)
       seasonal = target_analogue * R
     Otherwise: seasonal = persist
  5. prediction = 0.5 * persist + 0.5 * seasonal

- Long-lag regime (target_lag_days > 14):
  Full-season intensity ratio (unchanged from parent):
  1. Find target's annual analogue A (closest to target_end_date - 364 days).
  2. Season window: rows from A_date to min(last_date, A_date + 210 days).
  3. For each season row, find nearest row at date - 364 within 7 days; collect ratios.
  4. If >= 3 ratios: R = median, clip [0.5, 2.0], prediction = A * R.
     Else: fallback to A or median.

- Zero rows: 0.0. One row: that value.
- Final guard: force finite nonnegative output.
"""

import json
import os

import numpy as np
import pandas as pd


def find_analogue(df, target_date, max_days=7):
    """Find the row in df closest to target_date within max_days.
    Returns (date, admissions) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    if date_diffs[idx] <= pd.Timedelta(days=max_days):
        return df.loc[idx, "date"], float(df.loc[idx, "admissions"])
    return None, None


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
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        last_admissions = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: blended seasonal-ratio analogue
            persist = last_admissions

            # Find target's annual analogue
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            target_analogue_val = find_analogue(df, target_analogue_date)

            # Find recent observation's annual analogue
            recent_analogue_date = last_observed_date - pd.Timedelta(days=364)
            recent_analogue_val = find_analogue(df, recent_analogue_date)

            if (
                target_analogue_val[1] is not None
                and recent_analogue_val[1] is not None
                and recent_analogue_val[1] > 0
            ):
                R = persist / recent_analogue_val[1]
                R = max(0.5, min(2.0, R))
                seasonal = target_analogue_val[1] * R
            else:
                seasonal = persist

            prediction = 0.5 * persist + 0.5 * seasonal

        else:
            # Long-lag: full-season intensity ratio (unchanged from parent)
            if n_rows >= 55:
                # Step 1: Find target's annual analogue
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A_date = df.loc[target_analogue_idx, "date"]
                A = float(df.loc[target_analogue_idx, "admissions"])

                # Step 2: Define season window
                season_end = min(last_observed_date, A_date + pd.Timedelta(days=210))
                season_mask = (df["date"] >= A_date) & (df["date"] <= season_end)
                season_rows = df[season_mask]

                # Step 3: For each season row, find its annual analogue within 7 days
                ratios = []
                for _, row in season_rows.iterrows():
                    obs_date = row["date"]
                    obs_value = float(row["admissions"])
                    analogue_date = obs_date - pd.Timedelta(days=364)
                    date_diffs = (df["date"] - analogue_date).abs()
                    analogue_idx = date_diffs.idxmin()
                    if date_diffs[analogue_idx] <= pd.Timedelta(days=7):
                        analogue_value = float(df.loc[analogue_idx, "admissions"])
                        if analogue_value > 0:
                            ratios.append(obs_value / analogue_value)

                # Step 4: Compute prediction
                if len(ratios) >= 3:
                    R = float(np.median(ratios))
                    R = max(0.5, min(2.0, R))
                    prediction = A * R
                else:
                    if A > 0:
                        prediction = A
                    else:
                        if n_rows >= 52:
                            prediction = float(df["admissions"].iloc[-52:].median())
                        else:
                            prediction = float(df["admissions"].median())
            else:
                # n_rows < 55: use A if found and > 0, else median of all values
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()
                A = float(df.loc[target_analogue_idx, "admissions"])
                if A > 0:
                    prediction = A
                else:
                    prediction = float(df["admissions"].median())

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
