

```python
"""
Seasonal ratio scaling for short lags.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21:
     a. Find p_target = observation closest to (target_end_date - 364 days) within 7-day window.
     b. Find p_last = observation closest to (last_date - 364 days) within 7-day window.
     c. If both found and p_last > 0: ratio = last / p_last, clip to [0.1, 10.0],
        prediction = p_target * ratio.
     d. If p_last not found or <= 0: prediction = last (persistence fallback).
     e. If p_target not found: prediction = last (persistence fallback).
  4. If lag > 21: prediction = p_target (plain seasonal naive).
     If p_target not found: fallback to median of all admissions.
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  For short lags (<= 21 days), the last observation and its prior-year counterpart
  are in the same seasonal phase, making the ratio last/p_last a reliable estimate
  of the current season's relative intensity. Scaling the prior-year target by this
  ratio captures both the seasonal trajectory and the current season's intensity,
  using information (seasonal shape) that pure persistence discards.
  For long lags (> 21 days), the ratio between last and p_last is unreliable due to
  potential seasonal change over the gap (up to 203 days), so we use plain seasonal
  naive (prior-year same-week value) without ratio correction.

Control trace:
  target_end_date=2024-11-23, last_date=2024-11-09, lag=14 <= 21.
  p_target: closest to 2023-11-25 -> found with value 178.
  p_last: closest to 2023-11-11 -> found with value 88.
  ratio = 55/88 = 0.625, clipped to [0.1, 10.0] -> 0.625.
  prediction = 178 * 0.625 = 111.25.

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
            # Short-lag branch: seasonal ratio scaling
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

                if found_last and p_last > 0:
                    ratio = last / p_last
                    ratio = min(10.0, max(0.1, ratio))
                    prediction = p_target * ratio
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