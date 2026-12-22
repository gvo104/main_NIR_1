

```python
"""
Additive seasonal adjustment for short lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21:
     a. Find p_target = observation closest to (target_end_date - 364 days) within 7-day window.
     b. Find p_last = observation closest to (last_date - 364 days) within 7-day window.
     c. If both found: prediction = last + 0.8 * (p_target - p_last).
     d. If p_target not found: prediction = last (persistence fallback).
     e. If p_last not found: prediction = last (persistence fallback).
  4. If lag > 21: prediction = p_target (plain seasonal naive).
     If p_target not found: fallback to median of all admissions.
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  The multiplicative ratio last/p_last is unstable when p_last is small (common in
  off-peak or early-season weeks), producing predictions that hit the clip bound and
  diverge from truth. The additive adjustment last + alpha*(p_target - p_last) avoids
  division by p_last entirely, giving bounded predictions that track the observed level.
  Alpha=0.8 damps the seasonal shift to avoid over-correction when the prior-year
  shape differs from the current season.

Control trace:
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 <= 21.
  p_target: closest to 2023-11-25 -> found with value 178.
  p_last: closest to 2023-11-11 -> found with value 88.
  prediction = 55 + 0.8 * (178 - 88) = 55 + 72.0 = 127.0.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns (found: bool, value: float or None).
    """
    diffs = (history_dates - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return False, None
    idx = diffs[mask].idxmin()
    return True, float(history_values.loc[idx])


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
            # Short-lag branch: additive seasonal adjustment
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: persistence
                prediction = last
            else:
                p_last_date = last_date - pd.Timedelta(days=364)
                found_last, p_last = find_closest(
                    history["date"], history["admissions"], p_last_date
                )

                if found_last:
                    # Additive seasonal adjustment: no division by p_last
                    alpha = 0.8
                    prediction = last + alpha * (p_target - p_last)
                else:
                    # Fallback: persistence
                    prediction = last
        else:
            # Long-lag branch: plain seasonal naive
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())
            else:
                prediction = p_target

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