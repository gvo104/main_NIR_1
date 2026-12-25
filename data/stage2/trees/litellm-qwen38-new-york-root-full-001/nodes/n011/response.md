

```python
"""
Geometric mean of seasonal-ratio and persistence for weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):
    1. Compute target_last_year = target_end_date - 364 days.
    2. Find the observation closest to target_last_year; call its value seasonal_val.
    3. Compute last_obs_last_year = last_date - 364 days.
    4. Find the observation closest to last_obs_last_year; call its value recent_last_year.
    5. If recent_last_year > 0: seasonal_ratio_pred = seasonal_val * (last_val / recent_last_year).
       Else: seasonal_ratio_pred = last_val (persistence fallback).
    6. persistence = last_val.
    7. prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1)).
       The max(..., 1) on persistence avoids sqrt(0) when last_val is 0.
    8. Clamp to max(0, prediction).
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): The geometric mean hedges between the seasonal-ratio estimate
    (which captures the seasonal trajectory shape and year-over-year intensity) and the
    persistence forecast (the last observed value). When the ratio is extreme (very high
    or very low), the geometric mean pulls the prediction toward a more conservative
    middle ground, reducing tail errors that inflate MAE.
  - Long gaps (> 28 days): The last observation is from a different seasonal phase,
    so we anchor to the same calendar period last year (seasonal naive).

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: geometric mean of seasonal-ratio and persistence
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            # Fallback: use persistence for seasonal_ratio_pred
            seasonal_ratio_pred = last_val

        persistence = last_val
        prediction = (max(seasonal_ratio_pred, 0.0) * max(persistence, 1.0)) ** 0.5
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```