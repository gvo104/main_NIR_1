"""
Long-lag multi-year seasonal anchor for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  Use the admissions value of the last observation (persistence).

- If lag_days > 28 (long-lag / seasonal gap):
  1. For each year offset in [364, 728, 1092] days (1, 2, 3 years prior):
     a. Compute prior_date = target_end_date - timedelta(days=offset)
     b. Define ±21-day window around prior_date
     c. Collect all history observations with dates in this window
     d. If count >= 1, record the median of those observations as that year's anchor
  2. Collect all available year-anchors into a list (typically 2 entries for 83+ row histories)
  3. py_anchor = median of the year-anchor list (if non-empty); else fallback to current_median
  4. For level scaling, use ±182d window around the most recent prior year (offset=364)
     to avoid mixing different seasonal intensities in the denominator
  5. Apply level scaling: prediction = py_anchor * (current_median / py_median) if conditions met
  6. Fallback: if no prior-year observations found in any window, use current_median

Deviation from parent:
  The parent used only the most recent prior year's ±21d window median as the seasonal anchor,
  discarding the second (and third) prior year's information entirely. This version collects
  anchors from ALL available prior years (up to 3) and takes the median across them, reducing
  variance in the seasonal estimate. For the 7 long-lag origins with 161-203 day gaps, a single
  prior-year peak can be atypically high or low; the median across 2+ years is more robust.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
  - lag_days=203 > 28, so long-lag branch is taken.
  - Year 1 (offset=364): prior_date = 2023-11-17, window [2023-10-27, 2023-12-08]
    Contains 2023-11-18 (360) and neighbors → anchor_1 = median of those observations
  - Year 2 (offset=728): prior_date = 2022-11-17, window [2022-10-27, 2022-12-08]
    Contains observations from the 2022 season → anchor_2 = median of those
  - Year 3 (offset=1092): prior_date = 2021-11-17, window [2021-10-27, 2021-12-08]
    No observations (history starts 2022-10-01) → no anchor
  - py_anchor = median([anchor_1, anchor_2]) — differs from parent's single-year median
  - Level scaling: ±182d around 2023-11-17 → [2023-05-18, 2024-05-19]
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
        # --- Long-lag branch: multi-year seasonal anchor ---
        target_ts = pd.Timestamp(target_end_date)

        # Step 1-2: Collect year-anchors from all available prior years
        year_offsets = [364, 728, 1092]
        year_anchors = []

        for offset in year_offsets:
            prior_date = target_ts - pd.Timedelta(days=offset)
            window_start = prior_date - pd.Timedelta(days=21)
            window_end = prior_date + pd.Timedelta(days=21)

            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            obs = df.loc[mask, "admissions"]

            if len(obs) >= 1:
                year_anchors.append(float(obs.median()))

        # Step 3: py_anchor = median of year-anchor list
        if len(year_anchors) > 0:
            py_anchor = float(np.median(year_anchors))
        else:
            # Fallback: no prior-year observations found in any window
            py_anchor = current_median

        # Step 4: Level scaling using ±182d window around most recent prior year only
        most_recent_prior_date = target_ts - pd.Timedelta(days=364)
        level_window_start = most_recent_prior_date - pd.Timedelta(days=182)
        level_window_end = most_recent_prior_date + pd.Timedelta(days=182)

        level_mask = (df["date"] >= level_window_start) & (
            df["date"] <= level_window_end
        )
        level_obs = df.loc[level_mask, "admissions"]
        window_len = len(level_obs)

        # Step 5: Apply level scaling if conditions are met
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
