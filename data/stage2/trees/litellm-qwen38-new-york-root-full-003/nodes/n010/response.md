

```python
"""
Persistence for short-lag branch, annual analogue for long-lag branch.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: use the last observed value (persistence). Rationale:
  influenza admissions trend sharply week-to-week, so a 3-week mean dilutes
  the current trajectory. The persistence baseline (MAE 370.46) outperforms
  the parent hybrid (MAE 503.91) because 28 of 35 origins have a 14-day lag
  where the last value is a stronger predictor than the mean of the last 3.
- If lag_days > 28: use the annual analogue logic from the parent.
  ref_date = target_end_date - 364 days; find the row closest to ref_date
  within ±14 days; fallback to median of rows in same calendar month/year as
  ref_date; if still none, overall median.

Applicability: This direction corrects the parent's regression on short-lag
origins by replacing the 3-week mean with the single most recent observation,
while preserving the seasonal analogue for longer lags where recent data is
from a different season.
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
        # Short-lag branch: persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: annual analogue (same week last year, 364 days = 52 weeks)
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