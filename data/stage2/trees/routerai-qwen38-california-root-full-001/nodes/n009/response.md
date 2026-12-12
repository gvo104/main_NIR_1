```python
"""
Level-adjusted seasonal index for one-week-ahead forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days (preserves day-of-week).
  2. Find the observation closest to prior_target_date; if within 21 days, use it as py_target_val.
  3. Define a prior-year window: all observations within [prior_target_date - 182d, prior_target_date + 182d].
  4. Compute py_median = median of observations in that window.
  5. Compute current_median = median of all observations in history.
  6. If py_target_val > 0, py_median > 0, and window has >= 4 observations:
       prediction = py_target_val * (current_median / py_median)
     This level-ratio corrects for interannual intensity shifts.
  7. Fallback: py_target_val if available, else current_median.

- If lag_days <= 28 (short-lag):
  Use the mean of the last min(4, n) observations as a simple recent-level baseline.

Applicability:
- Long-lag: Last observation is stale (e.g., spring data when target is in peak flu season).
  The prior-year same-week provides the correct seasonal anchor; the level ratio adjusts
  for overall intensity differences between the current and prior seasons.
- Short-lag: Data is recent enough that a simple level estimate suffices.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- prior_target_date = 2023-11-18, closest obs value = 360
- Prior-year window [2023-05-19, 2024-05-19] contains ~52 observations from history
- level_ratio = current_median / py_median (expected in [0.5, 2.0])
- prediction = 360 * level_ratio, expected in [180, 720]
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
    last_obs_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_obs_date).days

    # Overall median (ultimate fallback)
    current_median = float(df["admissions"].median())

    if lag_days > 28:
        # --- Long-lag branch: level-adjusted seasonal index ---
        prior_target_date = target_end_date - timedelta(days=364)

        # Find observation closest to prior_target_date
        target_ts = pd.Timestamp(prior_target_date)
        date_diffs = (df["date"] - target_ts).abs()
        idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[idx].days)

        if min_diff_days <= 21:
            py_target_val = float(df["admissions"].iloc[idx])

            # Prior-year window: ±182 days around prior_target_date
            window_start = pd.Timestamp(prior_target_date - timedelta(days=182))
            window_end = pd.Timestamp(prior_target_date + timedelta(days=182))

            window_mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            window_obs = df.loc[window_mask, "admissions"]
            window_len = len(window_obs)

            if window_len >= 4:
                py_median = float(window_obs.median())

                if py_target_val > 0 and py_median > 0:
                    level_ratio = current_median / py_median
                    prediction = py_target_val * level_ratio
                else:
                    prediction = py_target_val
            else:
                prediction = py_target_val
        else:
            # No observation close enough to prior-year target
            prediction = current_median

    else:
        # --- Short-lag branch: mean of last 4 observations ---
        k = min(4, n)
        prediction = float(df["admissions"].iloc[-k:].mean())

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction) or prediction < 0:
        prediction = current_median
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```