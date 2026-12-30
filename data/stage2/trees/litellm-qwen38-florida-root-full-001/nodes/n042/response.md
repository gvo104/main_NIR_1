

```python
"""
Robust seasonal median for long-lag forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: the most recent observation is the best short-horizon predictor.
     Set prediction = last_val.
  4. If lag_days > 28: compute seasonal_date = target_end_date - 364 days.
     Find all history rows where |row.date - seasonal_date| <= 21 days.
     If at least one row exists in that window, prediction = median of those rows' admissions.
     Otherwise expand the window to ±35 days. If still no rows, fall back to last_val.
  5. Ensure the prediction is finite and nonnegative; otherwise set to 0.

Rationale:
  The parent (n020) uses a single-point seasonal fallback (closest row to target_end_date - 364d).
  A single seasonal point is noisy; taking the median of all history rows within ±21 days of
  the seasonal date reduces variance in the long-lag forecast. This is expected to lower MAE
  on the 7 long-lag origins where the parent's single-point seasonal fallback adds ~44 extra
  error per origin versus pure persistence.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = (2024-11-16 - 2024-04-27).days = 203
  - 203 > 28 → long-lag branch
  - seasonal_date = 2024-11-16 - 364 days = 2023-11-18
  - Rows within ±21 days of 2023-11-18: includes 2023-11-18 (652) and potentially others
  - prediction = median of those values (>= 1 value in window)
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
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: robust seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        # Try ±21 days first
        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        window_21 = df.loc[mask_21, "admissions"]

        if len(window_21) >= 1:
            prediction = float(np.median(window_21.values))
        else:
            # Expand to ±35 days
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            window_35 = df.loc[mask_35, "admissions"]

            if len(window_35) >= 1:
                prediction = float(np.median(window_35.values))
            else:
                # No seasonal rows found; fall back to last value
                prediction = last_val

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