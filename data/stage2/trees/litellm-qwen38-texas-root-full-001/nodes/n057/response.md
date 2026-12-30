

```python
"""
Multi-week seasonal average for ratio components in Texas influenza hospital admissions.

Mechanism:
- If the last published observation is within 28 days of target_end_date (short-lag
  origins), the last observation is the best predictor (short-run persistence).
- If the last published observation is more than 28 days before target_end_date
  (long-lag origins), we compute a multiplicative seasonal ratio:
    ratio = seasonal_adm / ref_adm
  where seasonal_adm is the MEAN of all history observations within ±14 days of
  (target_end_date - 364 days), and ref_adm is the MEAN of all history observations
  within ±14 days of (last_obs_date - 364 days).
  The prediction is: last_obs * (1 + 0.2 * (ratio - 1))
  This uses a wider ±14-day window to average multiple weekly observations,
  reducing variance in both the numerator and denominator of the ratio compared
  to the parent's single-point (closest within 7 days) approach. The damping
  factor alpha=0.2 anchors the seasonal signal to the recent level.
- Fallback: if no observations exist in either window, or ref_adm is zero,
  use the last observation. If history is empty, use 0.0.

Deviation from parent: Replaced the single-point nearest-observation lookup
(within 7 days) with a multi-week mean over all observations within ±14 days.
This reduces the impact of anomalously high or low single weeks on the ratio.
"""

import json
import os
from datetime import timedelta

import pandas as pd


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
        last_obs_admissions = float(df["admissions"].iloc[-1])

        # Compute lag in days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: use last observation
            prediction = max(0.0, last_obs_admissions)
        else:
            # Long-lag: multiplicative seasonal ratio with multi-week averages
            seasonal_target = target_end_date - timedelta(days=364)
            ref_date = last_obs_date - timedelta(days=364)

            # Mean of all observations within ±14 days of seasonal_target
            mask_seasonal = (df["date"] - seasonal_target).abs() <= timedelta(days=14)
            seasonal_window = df.loc[mask_seasonal, "admissions"]

            # Mean of all observations within ±14 days of ref_date
            mask_ref = (df["date"] - ref_date).abs() <= timedelta(days=14)
            ref_window = df.loc[mask_ref, "admissions"]

            seasonal_adm = None
            if len(seasonal_window) > 0:
                seasonal_adm = float(seasonal_window.mean())

            ref_adm = None
            if len(ref_window) > 0:
                ref_adm = float(ref_window.mean())

            # Compute prediction using damped multiplicative ratio
            if seasonal_adm is not None and ref_adm is not None and ref_adm > 0:
                ratio = seasonal_adm / ref_adm
                prediction = max(0.0, last_obs_admissions * (1.0 + 0.2 * (ratio - 1.0)))
            else:
                # Fallback: no valid observations in either window
                prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```