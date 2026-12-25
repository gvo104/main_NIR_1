

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Adjustment for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Compute the ratio of last year's
  target-week value to last year's same-lag-week value. Specifically:
    obs_a = observation closest to (target_end_date - 364 days)
    obs_b = observation closest to (last_obs_date - 364 days)
    prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
  If obs_b_admissions == 0, fallback to last_obs_admissions.
- Long-lag regime (gap_days > 28): Use the annual analogue directly.
    obs_c = observation closest to (target_end_date - 364 days)
    prediction = obs_c_admissions
  If no row within 28 days of the target analogue date, fallback to 0.0.

Applicability: The seasonal ratio directly encodes the week-over-week seasonal
change from last year without parametric trend assumptions. This avoids the
confounding of trend and seasonality that plagues Holt's method over a full
seasonal cycle, where the seasonal decline is misinterpreted as a negative
trend, leading to under-forecasting in the rising phase.

Deviation from parent: Replaces Holt's double exponential smoothing with the
seasonal ratio approach for the short-lag branch. The long-lag annual-analogue
branch is preserved from the parent.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            min_diff = diffs.iloc[idx]

            if min_diff <= pd.Timedelta(days=28):
                prediction = float(history["admissions"].iloc[idx])
            else:
                prediction = 0.0
        else:
            # Short-lag: seasonal ratio adjustment
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)

            # Find obs_a: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            obs_a_admissions = float(history["admissions"].iloc[idx_a])

            # Find obs_b: closest to last_obs_analogue_date
            diffs_b = (history["date"] - last_obs_analogue_date).abs()
            idx_b = diffs_b.idxmin()
            obs_b_admissions = float(history["admissions"].iloc[idx_b])

            if obs_b_admissions > 0:
                prediction = last_obs_admissions * (obs_a_admissions / obs_b_admissions)
            else:
                prediction = last_obs_admissions

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```