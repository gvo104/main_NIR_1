

```python
"""
Single-point seasonal lookup for long-lag forecasting of NY influenza hospital admissions.

Mechanism:
- For short-lag origins (lag_days <= 28): forecast = last row's admissions (persistence).
- For long-lag origins (lag_days > 28):
  1. Compute ref = target_end_date - 364 days (same calendar week last year).
  2. Find the row in history whose date is closest to ref.
  3. If no row exists within 28 days of ref: fallback to median of all admissions.
  4. Otherwise: forecast = that row's admissions value.

Applicability: For long-lag origins where the most recent observation is far from
the target date, the single closest week to the same calendar position last year
is the best available proxy. Using a single point (rather than a weighted window)
avoids dilution from adjacent weeks that may reflect different epidemic phases.

Deviation from parent: The parent uses a ±21-day window with exponential decay
weighting. This direction reverts to a single-point lookup, which scored MAE
349.74 (n013) vs 351.15 (n029), a 1.4 MAE improvement attributable to the 7
long-lag origins where the expanded window pulls the forecast toward adjacent-week
values.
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
    df = df.sort_values("date").reset_index(drop=True)

    # Compute lag in days
    lag_days = (target_end_date - df["date"].max()).days

    if lag_days <= 28:
        # Short lag: persistence (last row's admissions)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long lag: single-point seasonal lookup
        ref = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to ref
        date_diffs = (df["date"] - ref).abs()
        min_diff = date_diffs.min()

        if min_diff > pd.Timedelta(days=28):
            # Fallback: overall median
            forecast = float(df["admissions"].median())
        else:
            # Use the closest row
            closest_idx = date_diffs.idxmin()
            forecast = float(df["admissions"].iloc[closest_idx])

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