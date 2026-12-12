"""
Long-lag low-base guard for prior-year anchor.

Mechanism:
- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations, with fallback to last obs then 0.

- If lag_days > 28 (long-lag / seasonal gap):
  1. prior_target_date = target_end_date - 364 days.
  2. Find closest history date within 21 days -> py_target_value.
  3. If py_target_value is missing, nonfinite, or <= 0, fallback to overall
     finite positive median, else last finite nonnegative value, else 0.
  4. current_ref = median of last min(4, n) observations.
  5. prior_ref_date = last_obs_date - 364 days.
  6. Find closest history date within 7 days of prior_ref_date -> prior_ref_value.
  7. If prior_ref_value is missing, nonfinite, <= 0, or < 30,
     or if current_ref is nonfinite or <= 0: prediction = py_target_value.
  8. Otherwise: raw = current_ref / prior_ref_value,
     adj = 1 + 0.25 * (raw - 1), clip adj to [0.75, 1.25],
     prediction = py_target_value * adj.
  9. Clamp to finite nonnegative.

Key difference from parent: The parent used a union window (all obs within 21 days of
each current_window_date - 364d) requiring >= 4 observations. This version uses a single
prior_ref_date (last_obs_date - 364d) with a 7-day search window, and adds a low-base guard:
if prior_ref_value < 30, scaling is suppressed entirely. This avoids unstable ratios when
the prior-year reference is near zero (e.g., 26 in the control case).

Control trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs = 360 -> py_target_value = 360
- current_ref = median([150, 178, 154, 151]) = 152.5
- prior_ref_date = 2023-04-29, closest obs = 26 -> prior_ref_value = 26
- prior_ref_value = 26 < 30 -> guard triggers, prediction = 360.0
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: mean of last min(4, n) observations
            k = min(4, n)
            prediction = float(df["admissions"].iloc[-k:].mean())
            if not np.isfinite(prediction) or prediction < 0:
                prediction = float(df["admissions"].iloc[-1])
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
        else:
            # Long-lag branch: prior-year anchor with low-base guard
            # Step 1-2: Find py_target_value
            prior_target_date = target_end_date - timedelta(days=364)
            target_ts = pd.Timestamp(prior_target_date)
            date_diffs = (df["date"] - target_ts).abs()
            idx = date_diffs.idxmin()
            min_diff_days = int(date_diffs.loc[idx].days)

            if min_diff_days <= 21:
                py_target_value = float(df["admissions"].iloc[idx])
            else:
                py_target_value = None

            # Step 3: Fallback if py_target_value is missing/nonfinite/<=0
            if (
                py_target_value is None
                or not np.isfinite(py_target_value)
                or py_target_value <= 0
            ):
                overall_median = float(df["admissions"].median())
                if np.isfinite(overall_median) and overall_median > 0:
                    prediction = overall_median
                else:
                    last_val = float(df["admissions"].iloc[-1])
                    if np.isfinite(last_val) and last_val >= 0:
                        prediction = last_val
                    else:
                        prediction = 0.0
            else:
                # Step 4: current_ref = median of last min(4, n) observations
                k = min(4, n)
                current_ref = float(np.median(df["admissions"].iloc[-k:]))

                # Step 5-6: prior_ref_date = last_obs_date - 364d, find closest within 7 days
                prior_ref_date = last_obs_date - timedelta(days=364)
                prior_ref_ts = pd.Timestamp(prior_ref_date)
                date_diffs2 = (df["date"] - prior_ref_ts).abs()
                idx2 = date_diffs2.idxmin()
                min_diff_days2 = int(date_diffs2.loc[idx2].days)

                if min_diff_days2 <= 7:
                    prior_ref_value = float(df["admissions"].iloc[idx2])
                else:
                    prior_ref_value = None

                # Step 7: Guard conditions
                if (
                    prior_ref_value is None
                    or not np.isfinite(prior_ref_value)
                    or prior_ref_value <= 0
                    or prior_ref_value < 30
                    or not np.isfinite(current_ref)
                    or current_ref <= 0
                ):
                    prediction = py_target_value
                else:
                    # Step 8: Compute ratio and adjustment
                    raw = current_ref / prior_ref_value
                    adj = 1.0 + 0.25 * (raw - 1.0)
                    adj = max(0.75, min(1.25, adj))
                    prediction = py_target_value * adj

                # Step 9: Clamp to finite nonnegative
                if not np.isfinite(prediction) or prediction < 0:
                    prediction = 0.0
                prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
