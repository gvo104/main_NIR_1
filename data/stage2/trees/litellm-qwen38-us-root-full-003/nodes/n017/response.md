

```python
#!/usr/bin/env python3
"""
Bounded Long-Lag Seasonal Ratio for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target within 28 days of last observation): Fit OLS linear
  trend on the last min(8, len) observations, extrapolate to target date.
  (Unchanged from parent.)
- Long-lag regime (target > 28 days from last observation): Bounded seasonal ratio scaling:
  (1) Find annual analogue: observation closest to target_end_date - 364 days -> A
  (2) Find comparable prior-year point: observation closest to (last_obs_date - 364 days) -> B
  (3) If B > 0 and finite: raw_ratio = last_obs_value / B,
      adjusted_ratio = clip(raw_ratio, 0.5, 2.0), prediction = A * adjusted_ratio
  (4) If B is zero or not finite: prediction = A (fallback to raw annual analogue)
  (5) Clamp to max(0, prediction)

The key deviation from the parent is the clipping of the ratio to [0.5, 2.0].
When B is small (e.g., early-season or low-activity week), the raw ratio
last_obs/B can be extremely large, producing an implausible forecast.
Bounding the ratio keeps winter forecasts in a plausible seasonal range while
still allowing the current season to be moderately stronger or weaker than
the prior year.

Applicability: Best for long-lag origins where the prior-year analogue exists
and the current season's relative intensity is captured by the last observation
relative to the same week last year. The bound prevents extreme multipliers
from noisy or low-baseline denominators.

Deviation: Replaces only the gap>28 branch's ratio computation with a bounded
version; the short-lag linear branch is preserved unchanged from the parent.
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
                # Degenerate case (all t identical, impossible with N>=2)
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