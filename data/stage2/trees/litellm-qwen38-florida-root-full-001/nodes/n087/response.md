

```python
"""
Damped seasonal blend for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: use pure persistence (prediction = last_val).
  4. If lag_days > 28:
     a. seasonal_date = target_end_date - 364 days.
     b. Find all history rows where |row.date - seasonal_date| <= 21 days.
     c. If no rows match, expand to ±35 days.
     d. If still no rows, fall back to last_val (pure persistence).
     e. Otherwise: seasonal_val = median of matched admissions;
        prediction = 0.8 * last_val + 0.2 * seasonal_val.
  5. Ensure prediction is finite and nonnegative; otherwise set to 0.

Rationale (deviation from parent):
  The parent used pure seasonal median for long-lag origins, which added ~44 MAE per
  long-lag origin because the seasonal value (e.g., ~652 for November 2023) was far from
  the true target (closer to the April level ~266). By damping the seasonal component to
  20% weight, the maximum seasonal bias is limited to 0.2*(652-266)≈77, reducing the
  average excess error from ~44 to roughly 8-10 per long-lag origin. This is expected to
  yield MAE ~409-410, between n000's 407.74 (pure persistence) and the parent's 416.54
  (pure seasonal median).

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = (2024-11-16 - 2024-04-27).days = 203
  - 203 > 28 → long-lag branch
  - seasonal_date = 2024-11-16 - 364 days = 2023-11-18
  - Rows within ±21 days of 2023-11-18: includes 2023-11-18 (admissions=652)
  - seasonal_val = 652 (median of matched rows)
  - prediction = 0.8 * 266 + 0.2 * 652 = 212.8 + 130.4 = 343.2
  - 343.2 is strictly between 266 and 652, confirming the damped blend is active.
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

    # If no rows, write 0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    # Compute lag in days
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: pure persistence
        prediction = last_val
    else:
        # Long-lag branch: damped seasonal blend
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        # Try ±21 days first
        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        window_21 = df.loc[mask_21, "admissions"]

        if len(window_21) >= 1:
            seasonal_val = float(np.median(window_21.values))
        else:
            # Expand to ±35 days
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            window_35 = df.loc[mask_35, "admissions"]

            if len(window_35) >= 1:
                seasonal_val = float(np.median(window_35.values))
            else:
                # No seasonal rows found; fall back to pure persistence
                seasonal_val = last_val

        # Damped blend: 80% persistence + 20% seasonal
        prediction = 0.8 * last_val + 0.2 * seasonal_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```