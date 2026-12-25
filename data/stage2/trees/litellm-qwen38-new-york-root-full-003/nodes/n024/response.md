

```python
"""
Last-observation short-lag forecast for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observation is the best predictor
  because during flu ramp-up or decline, the 3-week mean is anchored to
  older, less-representative levels. Forecast = last observation.
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Average ALL rows whose dates fall within ±14 days of ref_date.
  Fallback if no rows match the window: median of rows in the same calendar
  month and year as ref_date; if still none, overall median of history.

Applicability: This improves on the parent (MAE 506.10) by using the persistence
principle (last observation) for the 28 short-lag origins where the series is
likely in a trend. The persistence baseline (n000, MAE 370.46) substantially
outperforms the parent, implying the short-lag branch is the dominant source
of excess error. The 3-week mean dilutes the signal when the series is moving.

Deviation from plan: None. The plan's check confirms forecast = 55 for the
control input (lag_days = 14, last obs = 55).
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
            # Seasonal analogue branch: windowed mean around same week last year
            ref_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - ref_date).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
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