#!/usr/bin/env python3
"""
Long-lag shrink-clipped peak ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Use persistence (last observed value).
- Long-lag regime (target_lag_days > 14):
  1. Find the target's annual analogue: row closest to target_end_date - 364 days
     within 7 days -> A. If no such row, use median fallback (last 52 if n>=52, else all).
  2. Define last_season window: A_date <= date <= min(last_date, A_date + 210 days).
  3. Define prev_season window: A_date - 364d <= date <= min(last_date - 364d, A_date - 1d).
  4. peak_last = max admissions in last_season; peak_prev = max admissions in prev_season.
  5. If peak_last > 0 and peak_prev > 0 and A > 0:
     R = clip(peak_last / peak_prev, 0.5, 2.0)
     prediction = A * (0.5 + 0.5 * R)
     The 0.5+0.5*R shrinkage pulls the prediction toward the annual analogue A,
     reducing over-scaling from noisy low-denominator peak ratios.
  6. If A <= 0 or A missing: median of last 52 values if n_rows >= 52 else median of all.
  7. If peak prerequisites fail (either peak <= 0): prediction = A if A > 0 else median fallback.
- For n_rows < 55 in long-lag: use A if found and > 0, else median of all values.
- Zero rows: 0.0. One row: that value.

Deviation from parent: Replaces the full-season median-of-ratios approach with a
shrink-clipped peak ratio (peak_last/peak_prev clipped to [0.5, 2.0]), combined
with a (0.5 + 0.5*R) shrinkage factor toward the annual analogue A. This provides
a more stable intensity signal than the parent's median of all weekly ratios,
removing over-scaling and low-denominator ratio noise on the seven long-lag origins
while preserving the annual analogue anchor.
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
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: persistence
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: shrink-clipped peak ratio
            if n_rows >= 55:
                # Step 1: Find target's annual analogue within 7 days
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()

                if date_diffs_target[target_analogue_idx] <= pd.Timedelta(days=7):
                    A_date = df.loc[target_analogue_idx, "date"]
                    A = float(df.loc[target_analogue_idx, "admissions"])

                    # Step 2: Define last_season window
                    season_end_last = min(
                        last_observed_date, A_date + pd.Timedelta(days=210)
                    )
                    last_season_mask = (df["date"] >= A_date) & (
                        df["date"] <= season_end_last
                    )
                    last_season_rows = df[last_season_mask]

                    # Step 3: Define prev_season window
                    prev_start = A_date - pd.Timedelta(days=364)
                    prev_end = min(
                        last_observed_date - pd.Timedelta(days=364),
                        A_date - pd.Timedelta(days=1),
                    )
                    prev_season_mask = (df["date"] >= prev_start) & (
                        df["date"] <= prev_end
                    )
                    prev_season_rows = df[prev_season_mask]

                    # Step 4: Compute peaks
                    peak_last = (
                        float(last_season_rows["admissions"].max())
                        if len(last_season_rows) > 0
                        else 0.0
                    )
                    peak_prev = (
                        float(prev_season_rows["admissions"].max())
                        if len(prev_season_rows) > 0
                        else 0.0
                    )

                    # Step 5: Compute prediction
                    if peak_last > 0 and peak_prev > 0 and A > 0:
                        R = peak_last / peak_prev
                        R = max(0.5, min(2.0, R))
                        prediction = A * (0.5 + 0.5 * R)
                    else:
                        # Peak prerequisites fail
                        if A > 0:
                            prediction = A
                        else:
                            if n_rows >= 52:
                                prediction = float(df["admissions"].iloc[-52:].median())
                            else:
                                prediction = float(df["admissions"].median())
                else:
                    # No row within 7 days of annual analogue: median fallback
                    if n_rows >= 52:
                        prediction = float(df["admissions"].iloc[-52:].median())
                    else:
                        prediction = float(df["admissions"].median())
            else:
                # n_rows < 55: use A if found and > 0, else median of all values
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                date_diffs_target = (df["date"] - target_analogue_date).abs()
                target_analogue_idx = date_diffs_target.idxmin()

                if date_diffs_target[target_analogue_idx] <= pd.Timedelta(days=7):
                    A = float(df.loc[target_analogue_idx, "admissions"])
                    if A > 0:
                        prediction = A
                    else:
                        prediction = float(df["admissions"].median())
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
