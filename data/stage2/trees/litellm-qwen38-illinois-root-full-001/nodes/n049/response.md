

```python
#!/usr/bin/env python3
"""
Exponentially weighted momentum for short-lag forecasting of weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 28 (short-lag branch): Take the last min(5, len) observations.
  Compute successive differences (up to 4 weekly changes). Compute an exponentially
  weighted average (EWMA) of these changes with halving weights: the most recent
  change gets weight 1.0, the next gets 0.5, the next 0.25, etc.
  Set forecast = last_value + ewma_change. This gives more emphasis to recent
  acceleration while retaining robustness to a single outlier, compared to the
  parent's median-based approach.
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
            # Short-lag branch: exponentially weighted momentum
            N = min(5, len(df))
            if N < 2:
                # Fallback to persistence
                forecast = float(df["admissions"].iloc[-1])
            else:
                recent = df.iloc[-N:]
                y = recent["admissions"].values.astype(float)
                # Successive differences (N-1 changes), oldest to newest
                changes = np.diff(y)
                n_changes = len(changes)
                # Weights: 0.5^i where i=0 is the most recent change
                # For the array indexed 0..n_changes-1 (oldest to newest),
                # the weight for index j is 0.5^(n_changes-1-j)
                weights = 0.5 ** np.arange(n_changes - 1, -1, -1)
                ewma_change = float(np.dot(weights, changes) / np.sum(weights))
                last_value = float(y[-1])
                forecast = last_value + ewma_change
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