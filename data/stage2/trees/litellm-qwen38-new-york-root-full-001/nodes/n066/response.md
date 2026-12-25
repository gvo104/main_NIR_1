

```python
"""
Damped prior-year seasonal index for short lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute last_date, last, and lag = (target_end_date - last_date).days.
  3. If lag <= 21 (short-lag branch):
     - t = closest admission to (target_end_date - 364d) within 7 days
     - l = closest admission to (last_date - 364d) within 7 days
     - If last == 0: prediction = t if t > 0 else 0
     - If t is None: prediction = last (persistence fallback)
     - If l is None or l <= 0: prediction = t if t > 0 else last
     - Otherwise: ratio = t/l, clip to [0.25, 4.0],
       adj = 1 + 0.5*(ratio - 1), prediction = last * adj
  4. If lag > 21 (long-lag branch): plain seasonal naive
     - p = closest to (target_end_date - 364d) within 7 days
     - If found, prediction = p; else median of all admissions
  5. Clamp to >= 0, replace nonfinite with 0.

Rationale:
  For short lags (14 days), the prior-year week-over-week change is
  well-aligned seasonally. Multiplying the latest observation by a
  damped ratio of the prior-year target week to the prior-year last
  observation week captures seasonal ramp/decay that persistence misses.
  The damping factor of 0.5 and ratio clipping [0.25, 4.0] provide
  robustness against noisy or extreme ratios.

Control trace:
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 <= 21.
  t_date = 2024-11-23 - 364d = 2023-11-24; closest is 2023-11-25 -> t=178.
  l_date = 2024-11-09 - 364d = 2023-11-10; closest is 2023-11-11 -> l=88.
  ratio = 178/88 = 2.0227, adj = 1 + 0.5*(2.0227-1) = 1.5114.
  prediction = 55 * 1.5114 = 83.13.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns the value (float) or None if no observation is within max_days.
    On tie (equal absolute distance), returns the earliest date.
    """
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    # Among candidates within the window, find minimum absolute difference
    candidate_diffs = diffs[mask]
    min_diff = candidate_diffs.min()
    # Among those with the minimum difference, pick the earliest date
    tied_mask = candidate_diffs == min_diff
    tied_dates = history_dates[mask][tied_mask]
    earliest_idx = tied_dates.idxmin()
    return float(history_values.loc[earliest_idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter to observations published by issue_date
    history = history[history["date"] <= issue_date].copy()

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        last = float(history.loc[history["date"].idxmax(), "admissions"])
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: damped prior-year seasonal index
            t_date = target_end_date - pd.Timedelta(days=364)
            l_date = last_date - pd.Timedelta(days=364)

            t = find_closest(history["date"], history["admissions"], t_date)
            l = find_closest(history["date"], history["admissions"], l_date)

            if last == 0:
                prediction = float(t) if t is not None and t > 0 else 0.0
            elif t is None:
                prediction = last
            elif l is None or l <= 0:
                prediction = float(t) if t > 0 else last
            else:
                ratio = t / l
                if not np.isfinite(ratio):
                    ratio = 1.0
                ratio = max(0.25, min(4.0, ratio))
                adj = 1.0 + 0.5 * (ratio - 1.0)
                prediction = last * adj
        else:
            # Long-lag branch: plain seasonal naive
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p = find_closest(history["date"], history["admissions"], p_target_date)

            if p is not None:
                prediction = p
            else:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```