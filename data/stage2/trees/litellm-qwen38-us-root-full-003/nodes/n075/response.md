

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Adjustment for Short-Lag Origins.

Mechanism:
- Short-lag regime (gap <= 28 days): Multiply the last observation by the ratio
  of last year's target-week value (A) to last year's equivalent-of-last-obs value (B).
  This captures the 1-4 week seasonal drift (ramp-up or ramp-down) that pure
  persistence ignores.
  - A = admissions of the row whose date is closest to (target_end_date - 364 days)
  - B = admissions of the row whose date is closest to (last_obs_date - 364 days)
  - If B > 0 and finite: prediction = last_obs_value * (A / B)
  - Else: prediction = last_obs_value (persistence fallback)
- Long-lag regime (gap > 28 days): Persistence (last observation value).

The key difference from the parent (n075, MAE 6621.54) is that the short-lag
branch now uses seasonal ratio adjustment instead of pure persistence. The
parent's long-lag branch used bounded seasonal ratio scaling; this direction
simplifies long-lag to persistence and focuses the seasonal adjustment on the
short-lag case where it is most impactful (28 of 35 origins).

Applicability: Best for short-lag origins during seasonal transition periods
(Oct-Apr) where weekly admissions are changing significantly week-over-week.
The ratio A/B represents last year's week-over-week change between the
reference week and target week, applied to the current observation.

Control check (n075):
  target_end_date=2024-11-23, last_obs=2024-11-09 (2516), gap=14d (short-lag)
  A: closest to 2023-11-24 -> 2023-11-25 (4387)
  B: closest to 2023-11-09 -> 2023-11-11 (2776)
  prediction = 2516 * 4387/2776 ≈ 3976 > 2516 (persistence)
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

        if gap_days <= 28:
            # Short-lag: Seasonal ratio adjustment
            # A = observation closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()
            idx_a = diffs_a.idxmin()
            A = float(history["admissions"].iloc[idx_a])

            # B = observation closest to last_obs_date - 364 days
            ref_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - ref_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            if B > 0 and np.isfinite(B) and np.isfinite(A):
                prediction = last_obs_value * (A / B)
            else:
                # Fallback to persistence if prior-year data unavailable
                prediction = last_obs_value
        else:
            # Long-lag: Persistence
            prediction = last_obs_value

    # Clamp to non-negative
    prediction = max(0.0, prediction)

    # Ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```