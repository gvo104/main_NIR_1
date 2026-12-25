

```python
"""
Lag-aware recent/seasonal hybrid forecasting for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observations capture the current level well.
  Forecast = mean of the last 3 weeks (or fewer if history has <3 rows).
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Find the row with date closest to ref_date within ±14 days; forecast = that row's
  admissions. Fallback: median of rows in same calendar month/year as ref_date;
  if still none, overall median.

Applicability: This hybrid substantially improves on the pure annual analogue
(parent, MAE 532.71) by leveraging recent in-season data when available (28 of 35
origins have a 14-day lag where the last observation is just one week before the
target). For longer lags where the last observation is from a different season,
the annual analogue remains the best strategy.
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

    # Compute lag between last observation and target
    last_date = df["date"].max()
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Recent-data branch: mean of last 3 rows (or fewer if history is short)
        n = min(3, len(df))
        forecast = float(df["admissions"].tail(n).mean())
    else:
        # Seasonal analogue branch: same week last year (364 days = 52 weeks)
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            idx = date_diffs[mask].idxmin()
            forecast = float(df.loc[idx, "admissions"])
        else:
            # Fallback 1: median of rows in same calendar month and year as ref_date
            ref_month = ref_date.month
            ref_year = ref_date.year
            month_mask = (df["date"].dt.month == ref_month) & (
                df["date"].dt.year == ref_year
            )
            if month_mask.any():
                forecast = float(df.loc[month_mask, "admissions"].median())
            else:
                # Fallback 2: overall median of history
                forecast = float(df["admissions"].median())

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