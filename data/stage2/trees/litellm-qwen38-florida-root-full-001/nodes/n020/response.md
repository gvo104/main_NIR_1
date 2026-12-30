

```python
"""
Short-lag persistence with seasonal fallback for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: the most recent observation is the best short-horizon predictor.
     Set prediction = last_val.
  4. If lag_days > 28: find the row closest to (target_end_date - 364 days).
     If the closest row is within 35 days, use its admissions value as the seasonal
     fallback. Otherwise fall back to last_val.
  5. Ensure the prediction is finite and nonnegative; otherwise set to 0.

Rationale:
  28 of 35 validation origins have a 14-day lag between the latest released observation
  and target_end_date. In this regime, the last observed value is the most direct
  available predictor and outperforms ratio-based methods that dilute the level signal.
  For the remaining origins with longer lags (up to 203 days), a previous-year same-date
  level provides a reasonable seasonal anchor.

Control trace (issue_date=2024-11-13, target_end_date=2024-11-23):
  - Last row: 2024-11-09, admissions=347
  - lag_days = (2024-11-23 - 2024-11-09).days = 14
  - 14 <= 28 → short-lag branch → prediction = 347.0  ✓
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
        # Long-lag branch: seasonal fallback
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - seasonal_date).abs()
        idx = date_diffs.idxmin()
        min_gap = date_diffs.min()

        if min_gap <= pd.Timedelta(days=35):
            prediction = float(df.loc[idx, "admissions"])
        else:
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