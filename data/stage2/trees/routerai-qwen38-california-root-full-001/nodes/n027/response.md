```python
"""
Seasonal ratio scaling for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28 (short-lag):
   a. target_cand = target_end_date - 364 days
   b. Find observation in history nearest to target_cand → prior_target_val
   c. recent_cand = last_obs_date - 364 days
   d. Find observation nearest to recent_cand → prior_recent_val
   e. If prior_recent_val > 0: ratio = prior_target_val / prior_recent_val
      prediction = last_obs * ratio
   f. Fallback (prior_recent_val == 0): prediction = last_obs (persistence)
4. If gap_days > 28 (long-lag):
   a. Use ±14-day prior-year window mean around target_end_date - 364
   b. Fallback: ±28-day window mean
   c. Fallback: overall median
   d. Fallback for empty history: 0
5. Clamp to [0, inf). Write to ./working/prediction.json.

Applicability:
- Short-lag origins: The ratio captures intra-seasonal trajectory (ramp-up or
  decay) that persistence misses. When the season is growing or declining,
  scaling the last observation by the prior-year ratio projects the expected
  level at the target date.
- Long-lag origins: Recent data is stale; rely on prior-year seasonal signal
  via window mean.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09, gap = 14 days
- target_cand = 2023-11-24, nearest obs = 2023-11-25 (459)
- recent_cand = 2023-11-09, nearest obs = 2023-11-11 (231)
- ratio = 459/231 ≈ 1.987, prediction = 142 * 1.987 ≈ 282.1
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date):
    """Find the admission value in df nearest to target_date by absolute date difference."""
    diff = (df["date"] - target_date).abs()
    idx = diff.idxmin()
    return float(df.loc[idx, "admissions"])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: seasonal ratio scaling
            target_cand = target_end_date - pd.Timedelta(days=364)
            recent_cand = last_obs_date - pd.Timedelta(days=364)

            prior_target_val = find_nearest_obs(df, target_cand)
            prior_recent_val = find_nearest_obs(df, recent_cand)

            if prior_recent_val > 0:
                ratio = prior_target_val / prior_recent_val
                prediction = last_obs * ratio
            else:
                prediction = last_obs
        else:
            # Long-lag: prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```