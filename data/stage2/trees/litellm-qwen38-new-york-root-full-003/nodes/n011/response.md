

```python
"""
Windowed annual analogue for long-lag branch of NY influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observations capture the current level well.
  Forecast = mean of the last 3 weeks (or fewer if history has <3 rows).
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Instead of selecting a single closest row (as in the parent), we average ALL
  rows whose dates fall within ±14 days of ref_date. This windowed mean
  (typically 3-5 weekly observations) smooths reporting noise while preserving
  the seasonal level, making the forecast more robust to which single week
  happens to be "closest."
  Fallback if no rows match the window: median of rows in the same calendar
  month and year as ref_date; if still none, overall median of history.

Applicability: This improves on the parent (MAE 503.91) by reducing sensitivity
to a single noisy week in the 7 long-lag origins (lag 161-203 days) where the
annual analogue branch is used. The short-lag branch (28 of 35 origins) is
unchanged.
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
        # Seasonal analogue branch: windowed mean around same week last year
        ref_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - ref_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)

        if mask.any():
            # Average all rows within the ±14 day window
            forecast = float(df.loc[mask, "admissions"].mean())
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