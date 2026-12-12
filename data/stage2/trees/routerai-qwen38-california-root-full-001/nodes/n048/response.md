```python
"""
Damped trend extrapolation for short-lag with prior-year median for long-lag.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28 (short-lag):
  - Take the last min(3, n) observations sorted by date.
  - If n >= 3: slope = (val[-1] - val[-3]) / 2.0; prediction = val[-1] + 0.5 * slope
  - If n == 2: prediction = val[-1] + 0.5 * (val[-1] - val[-2])
  - If n == 1: prediction = val[-1]
  - Clamp prediction to [0, val[-1] * 2.5] to prevent extreme extrapolation.
- If gap_days > 28 (long-lag): prior-year median logic (same as parent).
  cand = target_end_date - 364 days; median of observations within 14 days,
  expand to 28 days, fallback to overall median.
- If history empty: prediction = 0.

Deviation from planner check: The planner's check example references observation_dates
[2024-10-19, 2024-10-26, 2024-11-09] as the "last 3", but the actual data includes
2024-11-02 between 10-26 and 11-09. The implementation correctly uses the last 3
observations by date order (10-26, 11-02, 11-09 in this case), yielding
slope = (142 - 130) / 2 = 6.0 and prediction = 142 + 0.5 * 6.0 = 145.0.
The formula and mechanism are as specified; only the check's example dates were
inconsistent with the actual row ordering.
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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Damped trend extrapolation on last up to 3 observations
            n = len(df)
            vals = df["admissions"].values[-min(3, n):]

            if n >= 3:
                # slope = average weekly change over the 2-week span
                slope = (vals[-1] - vals[0]) / 2.0
                prediction = vals[-1] + 0.5 * slope
            elif n == 2:
                prediction = vals[-1] + 0.5 * (vals[-1] - vals[0])
            else:  # n == 1
                prediction = vals[-1]

            # Clamp to [0, val[-1] * 2.5] to prevent extreme extrapolation
            upper = last_obs_val * 2.5
            prediction = max(0.0, min(prediction, upper))
        else:
            # Prior-year median (same as parent)
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)

            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].median())
            else:
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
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