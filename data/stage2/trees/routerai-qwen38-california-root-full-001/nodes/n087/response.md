```python
"""
Unscaled prior-year seasonal value for long-lag forecasting of weekly CA flu admissions.

Mechanism:
- If lag_days <= 28 (short-lag / recent data):
  prediction = last observation value (pure persistence).

- If lag_days > 28 (long-lag / seasonal gap):
  1. Compute prior_target_date = target_end_date - 364 days.
  2. Find the observation with date closest to prior_target_date.
  3. If within 21 days, prediction = that observation's admissions value directly (no ratio scaling).
  4. Fallback: median of all observations in history.
  5. If history empty, prediction = 0.

Clamp to [0, inf].

Deviation from parent: The parent used a level-adjusted seasonal index
(py_target_val * current_median / py_median) for the long-lag case. The hypothesis
is that this ratio is circular because current_median includes prior-year observations
that also appear in py_median, making the ratio biased. Using the raw prior-year value
avoids this systematic bias. The short-lag branch is simplified from a 0.7/0.3 blend
to pure persistence as specified by the direction.

Control check trace (target_end_date=2024-11-16, last_obs=2024-04-27, lag_days=203):
- lag_days=203 > 28, so long-lag branch is taken.
- prior_target_date = 2024-11-16 - 364 days = 2023-11-18
- Closest observation: 2023-11-18 (0 days away, within 21d)
- prediction = 360 (raw value, no scaling)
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

    if lag_days <= 28:
        # --- Short-lag branch: pure persistence ---
        prediction = float(df["admissions"].iloc[-1])
    else:
        # --- Long-lag branch: raw prior-year seasonal value ---
        prior_target_date = target_end_date - timedelta(days=364)
        target_ts = pd.Timestamp(prior_target_date)
        date_diffs = (df["date"] - target_ts).abs()
        idx = date_diffs.idxmin()
        min_diff_days = int(date_diffs.loc[idx].days)

        if min_diff_days <= 21:
            prediction = float(df["admissions"].iloc[idx])
        else:
            # No observation close enough to prior-year target; use median
            prediction = float(df["admissions"].median())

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