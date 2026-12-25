

```python
#!/usr/bin/env python3
"""
Short-Lag Persistence for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Use the last
  observation value directly as the prediction (persistence baseline).
  This replaces the parent's OLS linear trend extrapolation, which was shown
  to add noise and increase MAE on 28 of 35 origins.
- Long-lag regime (target > 28 days from last observation): Bounded seasonal
  ratio scaling (unchanged from parent):
  (1) Find annual analogue: observation closest to target_end_date - 364 days -> A
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0 and finite: raw_ratio = last_obs_value / B,
      adjusted_ratio = clip(raw_ratio, 0.5, 2.0), prediction = A * adjusted_ratio
  (4) If B is zero or not finite: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The key deviation from the parent is replacing the OLS linear trend in the
short-lag branch with simple persistence (last observation value). The parent
achieved MAE 7475.63; the persistence baseline (n000) achieved MAE 6332.71.
Since the only difference in the short-lag regime is trend vs. persistence,
and 28/35 origins use that branch, eliminating trend extrapolation error
should reduce overall MAE.

Applicability: Best for short-lag origins where the most recent observation
is a reasonable proxy for the target week (low seasonal drift over 1-4 weeks).
The long-lag branch handles seasonal extrapolation for origins where the last
observation is far from the target date.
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
            # Long-lag: Bounded seasonal ratio scaling
            # Step 1: Annual analogue - observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            # If A is missing or not finite, fallback to last_value
            if not np.isfinite(A):
                A = last_obs_value

            # Step 2: Comparable prior-year point - observation closest to last_obs_date - 364 days
            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            # Step 3 & 4: Apply bounded ratio scaling or fallback
            if B > 0 and np.isfinite(B):
                raw_ratio = last_obs_value / B
                adjusted_ratio = float(np.clip(raw_ratio, 0.5, 2.0))
                prediction = A * adjusted_ratio
            else:
                prediction = A

            # Step 5: Clamp to non-negative
            prediction = max(0.0, prediction)
        else:
            # Short-lag: Persistence (last observation value)
            prediction = last_obs_value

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