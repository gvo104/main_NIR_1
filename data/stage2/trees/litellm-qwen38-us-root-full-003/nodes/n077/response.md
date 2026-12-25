

```python
#!/usr/bin/env python3
"""
Long-Lag Additive Seasonal Bridge for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
  (Unchanged from parent.)
- Long-lag regime (target > 28 days from last observation): Additive seasonal bridge:
  (1) Compute A as the median of up to 3 history rows with dates closest to
      target_end_date - 364 days. If fewer than 3 rows exist, use the median of
      all available rows. If no rows are available, set A = last_value.
  (2) Compute B as the single history row with date closest to last_obs_date - 364 days.
  (3) If A and B are finite and B > 0: prediction = last_value + 0.5 * (A - B)
  (4) If B == 0: prediction = 0.5 * last_value + 0.5 * A
  (5) If A is non-finite: prediction = last_value
  (6) Clamp to max(0, prediction)

Rationale: The parent's multiplicative ratio (last_value / B) clipped to [0.5, 2.0]
can produce repeated overforecasts when the current spring checkpoint is much larger
than last year's. The additive bridge transfers half of the prior-year absolute change
from the comparable checkpoint (B) to the target-date analogue (A), preserving
target-date seasonality while anchoring to the current observed level.

Applicability: Best for long-lag origins (>28 days) where prior-year data exists for
both the target-date analogue and the comparable checkpoint. The additive form avoids
extreme multipliers from low-baseline denominators.

Deviation from parent: Replaces the bounded multiplicative ratio in the long-lag branch
with a damped additive transfer (0.5 * (A - B)) added to the last observed value.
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
        last_obs_value = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: Additive seasonal bridge
            # Step 1: A = median of up to 3 history rows closest to target_end_date - 364 days
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs_a = (history["date"] - target_last_year).abs()

            if n >= 3:
                top_k = diffs_a.nsmallest(3)
                A = float(history.loc[top_k.index, "admissions"].median())
            else:
                # Fewer than 3 rows: use median of all available
                A = float(history["admissions"].median())

            # If A is non-finite, fallback to last_value
            if not np.isfinite(A):
                A = last_obs_value

            # Step 2: B = single row closest to last_obs_date - 364 days
            last_obs_last_year = last_obs_date - pd.Timedelta(days=364)
            diffs_b = (history["date"] - last_obs_last_year).abs()
            idx_b = diffs_b.idxmin()
            B = float(history["admissions"].iloc[idx_b])

            # Step 3-5: Apply additive bridge or fallback
            if not np.isfinite(A):
                prediction = last_obs_value
            elif not np.isfinite(B):
                prediction = last_obs_value
            elif B > 0:
                prediction = last_obs_value + 0.5 * (A - B)
            else:
                # B == 0
                prediction = 0.5 * last_obs_value + 0.5 * A

            # Step 6: Clamp to non-negative
            prediction = max(0.0, prediction)
        else:
            # Short-lag: Linear trend extrapolation on last N observations
            N = min(8, n)
            window = history.iloc[-N:].reset_index(drop=True)

            t = np.arange(N, dtype=float)
            y = window["admissions"].values.astype(float)

            first_of_window = window["date"].iloc[0]
            t_target = (target_end_date - first_of_window).days / 7.0

            # OLS: y = a + b*t
            t_mean = t.mean()
            y_mean = y.mean()

            S_tt = np.sum((t - t_mean) ** 2)
            S_ty = np.sum((t - t_mean) * (y - y_mean))

            if S_tt == 0:
                prediction = max(0.0, y_mean)
            else:
                b = S_ty / S_tt
                a = y_mean - b * t_mean
                prediction = max(0.0, a + b * t_target)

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