"""
Exponentially distance-weighted prior-year window for weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
- If lag_days > 28 (long-lag / seasonal gap):
  prior_date = target_end_date - 364 days
  Filter to rows with finite admissions.
  Compute abs date difference from prior_date for each finite row.
  Select all rows where abs_diff <= 21 days (slightly wider than parent's 14).
  Compute weight_i = exp(-date_diff_i / 14.0) for each selected row.
  If sum of weights > 0: prediction = sum(weight_i * admissions_i) / sum(weight_i).
  Fallback if no rows within 21 days: mean of last min(4, n) finite admissions, or 0.
- Final safety: clamp to [0, inf).

Deviation from parent: The parent used a uniform +/-14-day window mean. This direction
replaces it with exponential distance weighting (tau=14 days) over a slightly wider
+/-21-day window. This anchors the forecast more tightly to the exact prior-year week
while still benefiting from smoothing over neighboring weeks, reducing bias from
averaging across a changing epidemic phase.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Ensure admissions column is numeric
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

    # Check for any finite admissions
    finite_mask = np.isfinite(df["admissions"].values)

    if n == 0 or not finite_mask.any():
        prediction = 0.0
    else:
        # Find the last row with a finite admissions value
        finite_indices = np.where(finite_mask)[0]
        last_finite_idx = finite_indices[-1]
        last_obs_date = df["date"].iloc[last_finite_idx]
        last_finite_value = float(df["admissions"].iloc[last_finite_idx])

        lag_days = (target_end_date - last_obs_date.to_pydatetime()).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: exponentially distance-weighted prior-year window
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)

            # Filter to finite rows only
            finite_df = df[finite_mask].copy().reset_index(drop=True)

            if len(finite_df) > 0:
                # Compute absolute date differences from prior_date in days
                date_diffs = (finite_df["date"] - prior_ts).abs()
                date_diff_days = date_diffs.dt.total_seconds() / 86400.0

                # Select rows within +/-21 days
                window_mask = date_diff_days <= 21.0
                window_rows = finite_df[window_mask]
                window_diffs = date_diff_days[window_mask]

                if len(window_rows) >= 1:
                    # Compute exponential weights with decay scale tau=14 days
                    weights = np.exp(-window_diffs.values / 14.0)
                    sum_weights = float(np.sum(weights))
                    if sum_weights > 0:
                        prediction = float(
                            np.sum(weights * window_rows["admissions"].values)
                            / sum_weights
                        )
                    else:
                        # Fallback (theoretically unreachable since exp > 0)
                        last_k = min(4, len(finite_df))
                        tail = finite_df["admissions"].iloc[-last_k:]
                        prediction = float(tail.mean())
                else:
                    # Fallback: mean of last min(4, n) finite admissions
                    last_k = min(4, len(finite_df))
                    tail = finite_df["admissions"].iloc[-last_k:]
                    prediction = float(tail.mean())
            else:
                prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        if n > 0 and finite_mask.any():
            prediction = float(df["admissions"].loc[finite_mask].median())
        else:
            prediction = 0.0
        prediction = max(0.0, prediction)

    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
