

```python
"""
Pure persistence for short-lag origins with annual analogue for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 (short-lag branch):
  forecast = last observed value (pure persistence)
- If lag_days > 28 (long-lag branch): annual analogue logic
  ref_date = target_end_date - 364 days; find closest row within ±14 days;
  fallback to median of same calendar month/year; then overall median.

Applicability: Pure persistence is the strongest short-horizon predictor because
the last observed value already reflects the current season level. The geometric
mean blend (parent) dampens this signal and empirically hurts MAE at 14-day
horizons. The long-lag branch retains the annual analogue approach since the
last observation may be too stale to be a good predictor.

Deviation from parent: Removed the seasonal reference lookup and geometric mean
computation from the short-lag branch, replacing it with direct persistence.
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
        # Compute lag between last observation and target
        last_date = df["date"].max()
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag branch: pure persistence
            forecast = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: annual analogue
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