

```python
"""
Single-point seasonal reference for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observation is the best predictor
  because during flu ramp-up or decline, persistence captures the trend.
  Forecast = last observation.
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Select the single row with the minimum absolute date difference to ref_date.
  Forecast = that row's admissions value.
- Fallback: if history is empty, forecast = 0.

Applicability: The parent (MAE 351.93) used a ±14-day windowed mean around
ref_date for the long-lag branch. The hypothesis is that the window includes
rows from the seasonal ramp-up or decline phase, biasing the mean away from
the true same-week value. Using only the single closest row gives a cleaner
seasonal reference. Evidence: n004 (single-point analogue, MAE 503.91)
outperformed n011 (windowed mean, MAE 506.10) with identical short-lag
branches, isolating a 2.2 MAE advantage for the single-point approach on
long-lag origins.

Deviation from plan: None. The check confirms forecast = 123 for the control
input (lag_days = 203, ref_date = 2023-11-18, closest row = 2023-11-18 with
admissions = 123).
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback for empty history
    if df.empty:
        forecast = 0.0
    else:
        # Ensure sorted by date so iloc[-1] corresponds to the latest observation
        df = df.sort_values("date").reset_index(drop=True)

        # Compute lag between last observation and target
        last_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Recent-data branch: use the single last observation
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Seasonal analogue branch: single closest row to ref_date
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            idx = date_diffs.idxmin()
            forecast = float(df.loc[idx, "admissions"])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```