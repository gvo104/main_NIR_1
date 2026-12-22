

```python
"""
Plain seasonal naive for long lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21: use the last observed admissions value (persistence).
  4. If lag > 21: find p_target = the observation closest to
     (target_end_date - 364 days) within a 7-day window.
     If found, prediction = p_target.
     If not found, prediction = median of all admissions (or 0 if empty).
  5. Clamp to nonnegative; replace nonfinite with 0.
     No ratio correction is applied.

Rationale:
  The parent's sqrt(last/p_last) ratio correction is harmful for long lags
  (161-203 days) because the stale observation's prior-year analogue is in a
  completely different seasonal phase, making the ratio noisy and misleading.
  Reverting to the plain prior-year same-week value should recover the ~13 MAE
  points lost versus the baseline seasonal naive.

Control trace:
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 21.
  p_target_date = 2024-11-16 - 364 days = 2023-11-18.
  Found at 2023-11-18 with value 123.
  prediction = 123.

Deviations: None. Implements the planner direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(history_dates, history_values, target_date, max_days=7):
    """Find the value in history closest to target_date within max_days.

    Returns (found: bool, value: float).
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
            # Persistence branch
            prediction = last
        else:
            # Long-lag branch: plain seasonal naive (no ratio correction)
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if found_target:
                prediction = p_target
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