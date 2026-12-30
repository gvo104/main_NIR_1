

```python
"""
Long-lag 52-week seasonal ratio for Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, sort by date, keep only rows with date <= issue_date.
- If no rows remain, predict 0.0.
- Compute lag_days = (target_end_date - last_obs_date).days.
- If lag_days <= 28 (short-lag): prediction = max(0, last_obs_admissions) [persistence].
- If lag_days > 28 (long-lag): apply seasonal ratio scaling.
  * target_seasonal_date = target_end_date - 364 days
  * base_seasonal_date = last_obs_date - 364 days
  * Find the history row closest to target_seasonal_date (within 7 days, tie → later date).
  * Find the history row closest to base_seasonal_date (within 7 days, tie → later date).
  * If target seasonal is missing → use last_val.
  * If base seasonal is missing or base_value <= 0 → use target seasonal value if valid, else last_val.
  * If both valid → prediction = max(0, last_val * target_seasonal_value / base_value).
- Replace nonfinite or negative values with 0.
- Write {"prediction": value} to ./working/prediction.json.

Rationale: When the last published observation is far from the target (long-lag origins),
the current season's level may differ from the prior year's. Scaling the prior-year
target-week value by the ratio (last_val / base_seasonal_value) adjusts for the
inter-seasonal level shift, reducing MAE on those origins compared to using the
prior-year value alone.

Control check (issue_date=2024-11-06, target_end_date=2024-11-16):
  last_date=2024-04-27, last_val=150, lag=203d > 28 → long-lag branch.
  target_seasonal = 2023-11-18 → found 2023-11-18, value=373.
  base_seasonal = 2023-04-29 → found 2023-04-29, value=110.
  prediction = 150 * 373 / 110 = 508.636...
"""

import json
import math
import os
from datetime import timedelta

import pandas as pd


def find_closest(df, target_date, max_days=7):
    """Find the row in df whose date is closest to target_date within max_days.
    If tied, choose the later date. Returns (date, value) or (None, None)."""
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if pd.isna(min_diff) or min_diff > pd.Timedelta(days=max_days):
        return None, None
    mask = date_diffs == min_diff
    candidates = df[mask]
    # If tied, choose the later date
    best_idx = candidates["date"].idxmax()
    return df.loc[best_idx, "date"], float(df.loc[best_idx, "admissions"])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: pure persistence
            prediction = max(0.0, last_val)
        else:
            # Long-lag: 52-week seasonal ratio
            target_seasonal_date = target_end_date - timedelta(days=364)
            base_seasonal_date = last_obs_date - timedelta(days=364)

            # Find closest match for target seasonal
            ts_date, ts_value = find_closest(df, target_seasonal_date, max_days=7)

            # Find closest match for base seasonal
            bs_date, bs_value = find_closest(df, base_seasonal_date, max_days=7)

            # Decision logic
            if ts_date is None:
                # Target seasonal missing: use last_val
                prediction = last_val
            elif bs_date is None or bs_value <= 0:
                # Base seasonal missing or non-positive: use target seasonal if valid
                prediction = ts_value
            else:
                # Both valid: apply ratio scaling
                prediction = last_val * ts_value / bs_value

    # Ensure finite nonnegative
    if prediction is None or not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```