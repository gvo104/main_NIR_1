

```python
#!/usr/bin/env python3
"""
Long-lag direct prior-year analogue for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Seasonal anchor
  using calendar-aligned prior-year values (unchanged from parent).

- Long-lag regime (target > 28 days from last observation): Direct prior-year analogue
  (1) target_analogue_date = target_end_date - 364 days
  (2) Find the history row with date closest to target_analogue_date; let its value be A and distance be dist.
  (3) If dist > 84 days or A <= 0 or not finite: prediction = last_value.
  (4) Otherwise: prediction = A.
  (5) Clamp to >= 0.
  (6) Fallback: if history has fewer than 52 rows (insufficient to cover a full prior year), prediction = last_value.

Rationale: The parent's multi-week median ratio (MAE 7486.23) regressed relative to
its predecessor n016 (6858.80). The added complexity of computing 8 weekly ratios
from the seasonal tail did not improve the 7 long-lag origins enough to offset
short-lag degradation. Using the prior-year value A directly at the target's
calendar position is the simplest seasonal signal and avoids ratio estimation noise
on the long-lag origins.

No new dependencies beyond the parent. All calendar alignment uses actual dates.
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
            # Long-lag: Direct prior-year analogue
            if n < 52:
                prediction = last_obs_value
            else:
                target_analogue_date = target_end_date - pd.Timedelta(days=364)
                diffs_a = (history["date"] - target_analogue_date).abs()
                idx_a = diffs_a.idxmin()
                A = float(history["admissions"].iloc[idx_a])
                dist = abs((history["date"].iloc[idx_a] - target_analogue_date).days)

                if not np.isfinite(A) or A <= 0 or dist > 84:
                    prediction = last_obs_value
                else:
                    prediction = A

            prediction = max(0.0, prediction)
        else:
            # Short-lag: Seasonal anchor (unchanged from parent)
            target_analogue_date = target_end_date - pd.Timedelta(days=364)
            comparable_date = last_obs_date - pd.Timedelta(days=364)

            # Find A: closest to target_analogue_date
            diffs_a = (history["date"] - target_analogue_date).abs()
            idx_a = diffs_a.idxmin()
            A_date = history["date"].iloc[idx_a]
            A = float(history["admissions"].iloc[idx_a])

            # Find B: closest to comparable_date
            diffs_b = (history["date"] - comparable_date).abs()
            idx_b = diffs_b.idxmin()
            B_date = history["date"].iloc[idx_b]
            B = float(history["admissions"].iloc[idx_b])

            # Check if closest dates are within 84 days of their anchors
            a_dist = abs((A_date - target_analogue_date).days)
            b_dist = abs((B_date - comparable_date).days)

            if a_dist > 84 or b_dist > 84:
                prediction = last_obs_value
            else:
                if B > 0 and np.isfinite(B):
                    ratio = last_obs_value / B
                    ratio = float(np.clip(ratio, 0.5, 2.0))
                    if A > 0 and np.isfinite(A):
                        prediction = A * ratio
                    else:
                        prediction = last_obs_value
                else:
                    if A > 0 and np.isfinite(A):
                        prediction = A
                    else:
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