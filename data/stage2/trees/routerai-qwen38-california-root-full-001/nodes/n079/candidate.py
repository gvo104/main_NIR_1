"""
Seasonal-ratio scaled prior-year for long-lag weekly CA flu admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv, sort by date.
- If n == 0 or no finite admissions, write 0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28: prediction = last finite admissions (persistence).
- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_date = target_end_date - 364 days; find closest finite row within 21 days.
     If found: prior_value = that row's admissions.
  2. Compute ratio: find the last finite observation (date_last, val_last).
     comparable_date = date_last - 364 days. Find closest finite row within 21 days.
     If found and comparable_value > 0: ratio = val_last / comparable_value, clamped to [0.3, 3.0].
     prediction = prior_value * ratio.
  3. Fallbacks:
     - If no prior_value found (distance > 21 days): use mean of last 4 finite values.
     - If no comparable_value found or comparable_value == 0: use prior_value unadjusted.
     - If prior_value also unavailable: use mean of last 4.
- Final safety: finite, nonnegative, floor at 0.

Deviation from parent: The long-lag branch now scales the prior-year value by the
ratio of the current season's last observation to the comparable prior-season
observation, correcting for inter-seasonal severity differences. This addresses
the bias when the current season runs at a different level than last year.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_closest_value(df_finite, target_ts, max_days=21):
    """Find the closest finite row to target_ts within max_days.
    Returns (value, date) or (None, None) if no row within max_days."""
    if len(df_finite) == 0:
        return None, None
    date_diffs = (df_finite["date"] - target_ts).abs()
    idx_closest = date_diffs.idxmin()
    closest_date = df_finite["date"].iloc[idx_closest]
    closest_value = float(df_finite["admissions"].iloc[idx_closest])
    date_distance = abs((closest_date - target_ts).days)
    if date_distance <= max_days:
        return closest_value, closest_date
    return None, None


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

        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: persistence on last finite admissions
            prediction = last_finite_value
        else:
            # Long-lag: seasonal-ratio scaled prior-year
            # Filter to finite rows only
            df_finite = df[finite_mask].reset_index(drop=True)

            # Step 1: Find prior_value
            prior_date = target_end_date - timedelta(days=364)
            prior_ts = pd.Timestamp(prior_date)
            prior_value, prior_found_date = find_closest_value(
                df_finite, prior_ts, max_days=21
            )

            # Step 2: Compute ratio
            date_last = last_obs_date
            val_last = last_finite_value
            comparable_date = date_last - timedelta(days=364)
            comparable_ts = pd.Timestamp(comparable_date)
            comparable_value, comparable_found_date = find_closest_value(
                df_finite, comparable_ts, max_days=21
            )

            # Step 3: Determine prediction
            if prior_value is None:
                # No prior_value found: use mean of last 4 finite values
                last_k = min(4, len(df_finite))
                tail = df_finite["admissions"].iloc[-last_k:]
                prediction = float(tail.mean())
            else:
                if comparable_value is not None and comparable_value > 0:
                    ratio = val_last / comparable_value
                    ratio = max(0.3, min(3.0, ratio))
                    prediction = prior_value * ratio
                else:
                    # No comparable_value found or comparable_value == 0: use prior_value unadjusted
                    prediction = prior_value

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
