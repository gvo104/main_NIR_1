```python
"""
Short-lag seasonal-ratio blend for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  1. Compute last_val = admissions of the last observation.
  2. Compute prior_target_date = target_end_date - 364 days.
  3. Find the history observation closest in date to prior_target_date (within ±21 days).
     Call its value py_val. If no observation found, use last_val.
  4. Compute py_median: median of observations in ±182-day window around prior_target_date.
     If fewer than 4 observations or py_median <= 0, use last_val.
  5. Compute current_median: median of all history admissions. If current_median <= 0, use last_val.
  6. Compute scaled_py = py_val * (current_median / py_median).
     Compute ratio = last_val / scaled_py (guard: if scaled_py == 0, use last_val).
     - If ratio < 0.7: prediction = 0.6 * last_val + 0.4 * scaled_py
     - Else: prediction = last_val
  7. If last_val == 0, set prediction = 0 (avoid inventing signal from zero).

- If lag_days > 28 (long-lag / seasonal gap):
  Same as parent: multi-week seasonal median with level adjustment.

Control check trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
  - lag_days=14 <= 28, so short-lag branch is taken.
  - last_val = 142.
  - prior_target_date = 2024-11-23 - 364d = 2023-11-23.
  - ±21d window: [2023-11-02, 2023-12-14].
  - 2023-11-25 is 2 days from 2023-11-23 → py_val = 459.
  - 2023-11-11 is 12 days from 2023-11-23 (not closest).
  - ±182d window: [2023-05-04, 2024-05-24].
  - py_median = median of observations in that window (will be > 0 with 111 rows).
  - current_median = median of all 111 observations.
  - scaled_py = 459 * (current_median / py_median).
  - ratio = 142 / scaled_py.
  - If ratio < 0.7: prediction = 0.6*142 + 0.4*scaled_py > 142 (captures upward trajectory).
  - Else: prediction = 142.
  - Either way, finite nonnegative.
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

    # Overall median (used in both branches)
    current_median = float(df["admissions"].median())

    if lag_days <= 28:
        # --- Short-lag branch: seasonal-ratio blend ---
        last_val = float(df["admissions"].iloc[-1])

        if not np.isfinite(last_val) or last_val < 0:
            prediction = 0.0
        elif last_val == 0:
            # Avoid inventing signal from zero
            prediction = 0.0
        else:
            # Step 2: prior_target_date
            prior_target_date = target_end_date - timedelta(days=364)
            prior_target_ts = pd.Timestamp(prior_target_date)

            # Step 3: Find closest observation to prior_target_date within ±21 days
            anchor_window_start = prior_target_ts - pd.Timedelta(days=21)
            anchor_window_end = prior_target_ts + pd.Timedelta(days=21)

            anchor_mask = (df["date"] >= anchor_window_start) & (
                df["date"] <= anchor_window_end
            )
            anchor_df = df.loc[anchor_mask]

            if len(anchor_df) == 0:
                # No observation in ±21d window → fallback to last_val
                prediction = last_val
            else:
                # Find the observation closest in date to prior_target_date
                date_diffs = (anchor_df["date"] - prior_target_ts).abs()
                closest_idx = date_diffs.idxmin()
                py_val = float(df.loc[closest_idx, "admissions"])

                # Step 4: py_median from ±182-day window
                level_window_start = prior_target_ts - pd.Timedelta(days=182)
                level_window_end = prior_target_ts + pd.Timedelta(days=182)

                level_mask = (df["date"] >= level_window_start) & (
                    df["date"] <= level_window_end
                )
                level_obs = df.loc[level_mask, "admissions"]

                if len(level_obs) < 4:
                    # Fewer than 4 observations → fallback to last_val
                    prediction = last_val
                else:
                    py_median = float(level_obs.median())

                    if py_median <= 0:
                        # py_median <= 0 → fallback to last_val
                        prediction = last_val
                    elif current_median <= 0:
                        # current_median <= 0 → fallback to last_val
                        prediction = last_val
                    else:
                        # Step 6: Compute scaled_py and ratio
                        scaled_py = py_val * (current_median / py_median)

                        if scaled_py == 0:
                            # Zero denominator guard → fallback to last_val
                            prediction = last_val
                        else:
                            ratio = last_val / scaled_py

                            if ratio < 0.7:
                                prediction = 0.6 * last_val + 0.4 * scaled_py
                            else:
                                prediction = last_val
    else:
        # --- Long-lag branch: multi-week seasonal median with level adjustment ---
        prior_target_date = target_end_date - timedelta(days=364)
        prior_target_ts = pd.Timestamp(prior_target_date)

        # ±21-day window around prior_target_date for py_anchor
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

        # ±182-day window around prior_target_date for py_median
        level_window_start = prior_target_ts - pd.Timedelta(days=182)
        level_window_end = prior_target_ts + pd.Timedelta(days=182)

        level_mask = (df["date"] >= level_window_start) & (
            df["date"] <= level_window_end
        )
        level_obs = df.loc[level_mask, "admissions"]
        window_len = len(level_obs)

        # Apply level scaling if conditions are met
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
```