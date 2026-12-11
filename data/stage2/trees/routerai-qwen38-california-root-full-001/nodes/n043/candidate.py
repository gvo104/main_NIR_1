"""
Long-lag multi-week seasonal median for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  Use the admissions value of the last observation (persistence).

- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Define a ±21-day window around prior_target_date.
  3. Select all history observations with dates in this window.
     - If count >= 2: py_anchor = median of those observations.
     - If count == 1: py_anchor = that single value.
     - If count == 0: fallback to current_median (median of all history admissions).
  4. Define a ±182-day window around prior_target_date for level scaling.
  5. Compute py_median = median of observations in the ±182d window.
  6. Compute current_median = median of all observations in history.
  7. If py_anchor > 0 and py_median > 0 and window_len >= 4:
       prediction = py_anchor * (current_median / py_median)
     Else:
       prediction = py_anchor
  8. Fallback if py_anchor is 0 or unavailable: prediction = current_median.

Deviation from parent:
  The parent used a single closest prior-year observation as the seasonal anchor.
  This version replaces it with the median of all observations within ±21 days of
  the prior target date, reducing variance in the seasonal anchor on long-lag origins
  where a single prior-year week may be an outlier.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
  - lag_days=203 > 28, so long-lag branch is taken.
  - prior_target_date = 2024-11-16 - 364d = 2023-11-18.
  - ±21d window: [2023-10-28, 2023-12-09].
  - Multiple weekly observations fall in this window (including 2023-11-18 with 360).
  - py_anchor = median of those observations (differs from parent's single 360).
  - ±182d window for py_median is computed.
  - prediction = py_anchor * (current_median / py_median), a finite nonnegative value.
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

    # If history is empty, write prediction 0
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Overall median (ultimate fallback)
    current_median = float(df["admissions"].median())

    if lag_days <= 28:
        # --- Short-lag branch: latest-week persistence ---
        last_val = float(df["admissions"].iloc[-1])
        if not np.isfinite(last_val) or last_val < 0:
            prediction = 0.0
        else:
            prediction = last_val
    else:
        # --- Long-lag branch: multi-week seasonal median with level adjustment ---
        prior_target_date = target_end_date - timedelta(days=364)
        prior_target_ts = pd.Timestamp(prior_target_date)

        # Step 2-3: ±21-day window around prior_target_date for py_anchor
        anchor_window_start = prior_target_ts - pd.Timedelta(days=21)
        anchor_window_end = prior_target_ts + pd.Timedelta(days=21)

        anchor_mask = (df["date"] >= anchor_window_start) & (
            df["date"] <= anchor_window_end
        )
        anchor_obs = df.loc[anchor_mask, "admissions"]
        anchor_count = len(anchor_obs)

        if anchor_count >= 2:
            py_anchor = float(anchor_obs.median())
        elif anchor_count == 1:
            py_anchor = float(anchor_obs.iloc[0])
        else:
            # No observations in the ±21d window; fallback
            py_anchor = current_median

        # Step 4-5: ±182-day window around prior_target_date for py_median
        level_window_start = prior_target_ts - pd.Timedelta(days=182)
        level_window_end = prior_target_ts + pd.Timedelta(days=182)

        level_mask = (df["date"] >= level_window_start) & (
            df["date"] <= level_window_end
        )
        level_obs = df.loc[level_mask, "admissions"]
        window_len = len(level_obs)

        # Step 6-7: Apply level scaling if conditions are met
        if py_anchor > 0 and window_len >= 4:
            py_median = float(level_obs.median())
            if py_median > 0:
                level_ratio = current_median / py_median
                prediction = py_anchor * level_ratio
            else:
                prediction = py_anchor
        else:
            # Fallback if py_anchor is 0 or window too small
            prediction = py_anchor if py_anchor > 0 else current_median

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
