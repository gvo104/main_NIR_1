

```python
"""
Damped trend short-lag forecast for NY influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28: use damped trend. Let last = admissions.iloc[-1],
  prev = admissions.iloc[-2]. trend = last - prev.
  forecast = last + 0.3 * trend, clipped to >= 0.
  If history has fewer than 2 rows, fall back to the single available value.
- If lag_days > 28: use the parent's windowed annual analogue
  (ref_date = target_end_date - 364d; mean of rows within ±14 days of ref_date;
  fallback to same-month median; fallback to overall median).

Applicability: During flu ramp-up or decline (common in Oct-Nov short-lag origins),
the series has momentum. The damped trend component (lambda=0.3) captures this
momentum, reducing MAE on short-lag origins where the parent uses pure persistence
and discards the trend signal.

Deviation from plan: None. The plan's check confirms forecast = 67.0 for the
control input (lag_days = 14, last obs = 55, prev obs = 15).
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
            # Short-lag branch: damped trend
            if len(df) >= 2:
                last = float(df["admissions"].iloc[-1])
                prev = float(df["admissions"].iloc[-2])
                trend = last - prev
                forecast = last + 0.3 * trend
            else:
                # Fallback: only one observation available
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