

```python
#!/usr/bin/env python3
"""
Damped trend extrapolation for short-lag origins with seasonal ratio for long-lag.

Mechanism:
- Short-lag regime (gap_days <= 28): Damped linear trend extrapolation.
  (1) Take the last min(6, n) rows of history.
  (2) Assign x = 0, 1, ..., k-1 (week index).
  (3) Fit OLS: y = a + b*x.
  (4) gap_weeks = gap_days / 7.
  (5) prediction = last_value + 0.7 * b * gap_weeks.
  (6) If prediction < 0, clamp to 0.
  (7) If n < 3, fall back to last_value.
  (8) If OLS fails or produces non-finite values, use last_value.

- Long-lag regime (gap_days > 28): Seasonal ratio scaling (unchanged from parent).
  (1) A = admission closest to target_end_date - 364 days
  (2) B = admission closest to last_obs_date - 364 days
  (3) If B > 0: prediction = A * (last_value / B)
  (4) If B == 0: prediction = A
  (5) Clamp to non-negative

Key deviation from parent: The short-lag branch now uses a damped linear trend
on the last 6 weeks instead of the ratio-confidence gated seasonal anchor.
This captures the current seasonal trajectory (momentum) without over-extrapolating,
which is expected to reduce MAE during steep upturns or declines in active flu seasons.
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
    elif n < 3:
        prediction = float(history["admissions"].iloc[-1])
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Seasonal ratio scaling (unchanged from parent)
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            if B > 0:
                ratio = last_obs_value / B
                prediction = A * ratio
            else:
                prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Damped linear trend extrapolation
            k = min(6, n)
            recent = history["admissions"].iloc[-k:].values.astype(float)

            # Fit OLS: y = a + b*x where x = 0, 1, ..., k-1
            x = np.arange(k, dtype=float)

            try:
                mean_x = np.mean(x)
                mean_y = np.mean(recent)
                Sxx = np.sum((x - mean_x) ** 2)
                Sxy = np.sum((x - mean_x) * (recent - mean_y))

                if Sxx > 0 and np.isfinite(Sxx) and np.isfinite(Sxy):
                    b = Sxy / Sxx
                    gap_weeks = gap_days / 7.0
                    prediction = last_obs_value + 0.7 * b * gap_weeks
                else:
                    prediction = last_obs_value
            except Exception:
                prediction = last_obs_value

            # Clamp to non-negative
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0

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