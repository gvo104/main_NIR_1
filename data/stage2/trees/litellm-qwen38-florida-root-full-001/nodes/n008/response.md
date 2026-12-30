

```python
"""
Lag-aware blend of persistence and seasonal analogue for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json.
  2. Compute last_obs (last row) and target_end_date.
  3. Find seasonal_analogue = row closest to (target_end_date - 364 days).
     If the gap exceeds 21 days, set seasonal_analogue = None.
  4. Compute lag_days = (target_end_date - last_obs_date).days.
  5. If lag_days <= 28: alpha = 0.8 (weight on persistence).
     Else: alpha = 0.2 (weight on seasonal analogue).
  6. If seasonal_analogue is None: forecast = last_obs_val (pure persistence).
     Else: forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val.
  7. Ensure forecast is finite and nonnegative (clip to 0 if negative).

Applicability: Both short-lag (14-day gap) and long-lag (up to 203-day gap) origins.
For short-lag origins, the last observation is highly predictive and gets 80% weight.
For long-lag origins, the last observation is from a different season phase, so the
seasonal analogue gets 80% weight.

Deviation from parent: The parent used a uniform seasonal ratio mechanism that
underperformed the persistence baseline (MAE 437.50 vs 407.74). This direction
replaces the ratio with a simpler lag-dependent convex blend that gives more
weight to persistence for short-lag origins and more weight to the seasonal
analogue for long-lag origins.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: fewer than 2 rows
    if len(df) < 2:
        forecast = float(df.iloc[-1]["admissions"]) if len(df) == 1 else 0.0
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Step 2: last_obs = last row
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Step 4: Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Step 3: Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    # Step 5: Determine alpha based on lag
    if lag_days <= 28:
        alpha = 0.8
    else:
        alpha = 0.2

    # Step 6: Compute forecast
    if seasonal_gap > 21:
        # No reliable seasonal analogue, use pure persistence
        forecast = last_obs_val
    else:
        forecast = alpha * last_obs_val + (1 - alpha) * seasonal_analogue_val

    # Step 7: Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```