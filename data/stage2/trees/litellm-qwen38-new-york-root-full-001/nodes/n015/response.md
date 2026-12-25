

```python
"""
Long-lag damped current-to-prior-year ratio correction.

Mechanism:
  1. Read task.json and history.csv; filter to date <= issue_date.
  2. Compute lag = (target_end_date - last_observation_date).days.
  3. If lag <= 21: use the last observed admissions value (persistence).
  4. If lag > 21:
     a. Find p_target: the observation closest to (target_end_date - 364 days)
        within a 7-day window.
     b. If p_target is not found, fall back to median of all admissions (or 0).
     c. Otherwise, find p_last: the observation closest to (last_date - 364 days)
        within a 7-day window.
     d. If last > 0 and p_last > 0 and p_last is found:
        - factor = sqrt(last / p_last)
        - factor = clip(factor, 0.25, 4.0)
        - prediction = p_target * factor
     e. Else: prediction = p_target
  5. Clamp to nonnegative; replace nonfinite with 0.

Rationale:
  When the last observation is stale (lag > 21 days), the parent's seasonal
  naive (prior-year same-week) ignores the current-season intensity visible
  in the latest observation. If the latest observation is systematically above
  or below its prior-year same week, a damped ratio correction (square-root
  of the ratio, clipped) to the prior-year target should improve forecasts.
  The square-root damping and clipping limit damage from the 161-203 day gap
  and noisy ratios.

Control trace:
  target_end_date=2024-11-16, last_date=2024-04-27, lag=203 > 21.
  p_target: closest to 2023-11-18 -> found at 2023-11-18 with value 123.
  p_last: closest to 2023-04-29 -> found at 2023-04-29 with value 37.
  factor = sqrt(163/37) ≈ 2.099, clipped to [0.25, 4.0] -> 2.099.
  prediction = 123 * 2.099 ≈ 258.2.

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
            # Long-lag branch with damped ratio correction
            # Find prior-year target analogue
            p_target_date = target_end_date - pd.Timedelta(days=364)
            found_target, p_target = find_closest(
                history["date"], history["admissions"], p_target_date
            )

            if not found_target:
                # Fallback: median of all observations
                prediction = float(history["admissions"].median())
            else:
                # Find prior-year last-observation analogue
                p_last_date = last_date - pd.Timedelta(days=364)
                found_last, p_last = find_closest(
                    history["date"], history["admissions"], p_last_date
                )

                if found_last and last > 0 and p_last > 0:
                    factor = np.sqrt(last / p_last)
                    factor = min(4.0, max(0.25, factor))
                    prediction = p_target * factor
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