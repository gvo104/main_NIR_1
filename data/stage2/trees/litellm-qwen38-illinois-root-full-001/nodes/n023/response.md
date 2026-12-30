

```python
#!/usr/bin/env python3
"""
Median-change momentum for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Take the last min(5, len) observations.
  Compute successive differences (up to 4 weekly changes). Take the median of these changes.
  Set forecast = last_value + median_change. The median is less affected by a single
  anomalous week than the mean or a fitted slope, making it more robust than the linear
  trend used in the parent while remaining more responsive than pure persistence.
  - Fallback to persistence if fewer than 2 observations.
- If lag_days > 28 (long-lag branch): Use the annual analogue (target_end_date - 364 days)
  with the same fallback chain as the parent.

Clamp to max(0, forecast). Fallback: if history is empty, forecast = 0.0.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        forecast = 0.0
    else:
        last_observed_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_observed_date).days

        if lag_days <= 28:
            # Short-lag branch: median-change momentum
            N = min(5, len(df))
            if N < 2:
                # Fallback to persistence
                forecast = float(df["admissions"].iloc[-1])
            else:
                recent = df.iloc[-N:]
                y = recent["admissions"].values.astype(float)
                # Successive differences (N-1 changes)
                changes = np.diff(y)
                median_change = float(np.median(changes))
                last_value = float(y[-1])
                forecast = last_value + median_change
                forecast = max(0.0, forecast)
        else:
            # Long-lag branch: annual analogue logic (unchanged from parent)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = float(df["admissions"].median())

    # Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```