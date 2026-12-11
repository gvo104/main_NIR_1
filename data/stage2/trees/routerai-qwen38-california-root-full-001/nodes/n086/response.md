```python
"""
Pure last-week persistence for short-lag forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  prediction = last observation's admissions value directly (no blending).
  Rationale: n020 (pure last-week persistence, MAE 517.28) outperformed n042
  (0.7*last + 0.3*mean4, MAE 593.31) by 76.03 points across all 35 origins while
  sharing the identical long-lag branch, isolating the short-lag blend as the sole
  source of degradation. When the last published observation is the best single
  predictor, blending with the recent mean introduces negative bias.

- If lag_days > 28 (long-lag / seasonal gap):
  Retain the parent's level-adjusted seasonal index:
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Find the observation closest to prior_target_date; if within 21 days, use it as py_target_val.
  3. Define a prior-year window: all observations within [prior_target_date - 182d, prior_target_date + 182d].
  4. Compute py_median = median of observations in that window.
  5. Compute current_median = median of all observations in history.
  6. If py_target_val > 0, py_median > 0, and window has >= 4 observations:
       prediction = py_target_val * (current_median / py_median)
  7. Fallback: py_target_val if available, else current_median, else 0.

Applicability:
- Short-lag: When data is recent (within 28 days of target), the last observation
  is the best single predictor. No adjustment is applied.
- Long-lag: Last observation is stale; prior-year same-week provides seasonal anchor
  with level adjustment.

Control check trace (target_end_date=2024-11-23, last_obs=2024-11-09, lag_days=14):
- lag_days=14 <= 28, so short-lag branch is taken.
- last_val = 142
- prediction = 142 (pure persistence, no blending)
- Expected: 142 ✓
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

    # Overall median (ultimate fallback for long-lag branch)
    current_median = float(df["admissions"].median())

    if lag_days <= 28:
        # --- Short-lag branch: pure last-week persistence ---
        last_val = float(df["admissions"].iloc[-1])

        if not np.isfinite(last_val) or last_val < 0:
            prediction = 0.0
        else:
            prediction = last_val
    else:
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