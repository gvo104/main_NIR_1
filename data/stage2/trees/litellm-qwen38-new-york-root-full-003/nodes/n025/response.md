

```python
"""
Single-point annual analogue for long-lag branch of NY influenza hospital admissions forecasting.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: the most recent observations capture the current level well.
  Forecast = mean of the last 3 weeks (or fewer if history has <3 rows).
- If lag_days > 28: the annual analogue is more appropriate since recent data
  may be from a different season. Compute ref_date = target_end_date - 364 days.
  Find the single row in history whose date is closest to ref_date (minimum
  absolute date difference). Use that row's admissions value as the forecast.
  Fallback: if history is empty, forecast = 0.0.

Applicability: This improves on the parent (MAE 506.10) by using a single
closest-week analogue instead of a ±14-day windowed mean. The wider window
can include weeks on the wrong side of the seasonal peak, diluting the
reference level. The single-point approach is more precise for the 7 long-lag
origins (lag 161-203 days) where the annual analogue branch is used. The
short-lag branch (28 of 35 origins) is unchanged from the parent.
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

    # Fallback: if history is empty
    if df.empty:
        forecast = 0.0
    else:
        # Compute lag between last observation and target
        last_date = df["date"].max()
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Recent-data branch: mean of last 3 rows (or fewer if history is short)
            n = min(3, len(df))
            forecast = float(df["admissions"].tail(n).mean())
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