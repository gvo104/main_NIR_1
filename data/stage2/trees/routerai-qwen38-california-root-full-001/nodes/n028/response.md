```python
"""
Seasonal blend for short-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28 (short-lag branch):
   - Compute cand = target_end_date - 364 days (prior-year same week).
   - Find the observation nearest to cand by absolute date difference.
   - If that observation is within 60 days of cand:
     prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val
   - Fallback (no observation within 60 days of cand):
     prediction = last_obs_admissions (persistence)
4. If gap_days > 28 (long-lag branch, same as parent):
   - Compute cand = target_end_date - 364 days.
   - Find all observations within ±21 days of cand.
     - If any exist: prediction = max of their admissions values.
     - Fallback 1: widen to ±35 days, take max.
     - Fallback 2: overall median.
     - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
When the influenza season is in a rapid ramp-up phase (recent values trending
sharply upward), pure persistence underestimates the target week. Blending the
last observation with the prior-year same-week value at 50/50 weight captures
the seasonal acceleration, reducing under-prediction on short-lag origins where
the target falls in the rising phase of the season.

Deviation from parent: The parent uses pure persistence for gap_days <= 28.
This version blends with the prior-year same-week value to capture seasonal
ramp-up dynamics, as specified by direction n013-d000.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag branch: blend last observation with prior-year same week
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            min_diff = diff.min()

            if min_diff <= pd.Timedelta(days=60):
                # Find the observation nearest to cand
                nearest_idx = diff.idxmin()
                prior_year_val = float(df.loc[nearest_idx, "admissions"])
                prediction = 0.5 * last_obs_admissions + 0.5 * prior_year_val
            else:
                # Fallback: no observation within 60 days of cand, use persistence
                prediction = last_obs_admissions
        else:
            # Long-lag branch: use prior-year peak-week max (same as parent)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: max of all observations within ±21 days of cand
            mask_21 = diff <= pd.Timedelta(days=21)
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].max())
            else:
                # Fallback 1: widen to ±35 days, take max
                mask_35 = diff <= pd.Timedelta(days=35)
                if mask_35.any():
                    prediction = float(df.loc[mask_35, "admissions"].max())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```