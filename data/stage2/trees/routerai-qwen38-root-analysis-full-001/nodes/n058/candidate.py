#!/usr/bin/env python3
"""
Short-lag seasonal momentum adjustment.

Mechanism:
- For short-lag origins (target_lag_days <= 14):
  1. Compute d_t = target_end_date - 364 days and d_l = last_date - 364 days.
  2. Find the nearest history rows to d_t and d_l by calendar date.
  3. If both nearest rows are within 7 days of their respective target dates,
     compute seasonal_delta = val_t - val_l and set
     prediction = max(0, last_val + seasonal_delta).
  4. If either prior-year date is missing or farther than 7 days, fall back
     to the parent short-lag branch: linear trend on the last min(6, n_rows)
     rows, using the last value if the fitted slope is negative or n_rows < 4.
- For long-lag origins (target_lag_days > 14):
  - n_rows >= 55: unscaled annual analogue (closest observation to target_end - 364d).
  - 4 <= n_rows < 55: median of all admissions.
  - n_rows < 4: last value.
- If history is empty: write 0.0.

All operations are deterministic nearest-date lookups and final clipping.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 14:
            # Short-lag: try seasonal momentum adjustment
            d_t = target_end_date - pd.Timedelta(days=364)
            d_l = last_date - pd.Timedelta(days=364)

            # Find nearest rows to d_t and d_l
            date_diffs_t = (df["date"] - d_t).abs()
            idx_t = date_diffs_t.idxmin()
            min_diff_t = date_diffs_t.min()

            date_diffs_l = (df["date"] - d_l).abs()
            idx_l = date_diffs_l.idxmin()
            min_diff_l = date_diffs_l.min()

            if min_diff_t <= pd.Timedelta(days=7) and min_diff_l <= pd.Timedelta(
                days=7
            ):
                val_t = float(df.loc[idx_t, "admissions"])
                val_l = float(df.loc[idx_l, "admissions"])
                seasonal_delta = val_t - val_l
                prediction = max(0.0, last_val + seasonal_delta)
            else:
                # Fallback to parent short-lag branch
                if n_rows < 4:
                    prediction = last_val
                else:
                    n_window = min(6, n_rows)
                    window = df.tail(n_window)
                    y = window["admissions"].values.astype(float)
                    x = np.arange(n_window, dtype=float)
                    coeffs = np.polyfit(x, y, 1)
                    b = coeffs[0]
                    a = coeffs[1]
                    if b < 0:
                        prediction = float(y[-1])
                    else:
                        x_target = (n_window - 1) + round(target_lag_days / 7)
                        prediction = a + b * x_target
                        if prediction < 0:
                            prediction = 0.0
        elif n_rows < 4:
            prediction = last_val
        elif n_rows < 55:
            prediction = float(df["admissions"].median())
        else:
            # Long-lag with sufficient history: unscaled annual analogue
            target_minus_52 = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - target_minus_52).abs()
            idx_a = date_diffs.idxmin()
            min_diff = date_diffs.min()
            if min_diff <= pd.Timedelta(days=7):
                prediction = float(df.loc[idx_a, "admissions"])
            else:
                prediction = float(df["admissions"].median())

    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
