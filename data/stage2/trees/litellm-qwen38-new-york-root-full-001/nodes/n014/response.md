

```python
"""
Short-lag multiplicative seasonal-ratio forecast.

Mechanism:
  1. Compute lag = (target_end_date - last_observation_date).days.
  2. If lag <= 21 (short-lag branch):
     - Let last = admissions at the most recent observation.
     - Find p_target: the admissions value at the observation closest to
       (target_end_date - 364 days), within a 7-day tolerance.
     - Find p_last: the admissions value at the observation closest to
       (last_date - 364 days), within a 7-day tolerance.
     - If last > 0, p_last > 0, and p_target is found:
         factor = clip(p_target / p_last, 0.25, 4.0)
         prediction = last * factor
       This captures the prior-year seasonal slope between the comparable
       last week and the target week, scaled to the current level.
     - Otherwise fall back to persistence: prediction = last.
  3. If lag > 21 (long-lag branch):
     - Use the prior-year same-week value (seasonal naive): closest
       observation to (target_end_date - 364 days) within 7 days.
     - Fallback: median of all admissions if no match.
     - If history is empty: prediction = 0.
  4. Clamp to nonnegative; replace non-finite values with 0.

Applicability: Works for all 35 rolling origins. The short-lag branch
improves on plain persistence by incorporating the prior-year seasonal
trajectory when both anchor points exist and the denominator is nonzero.

Deviations: None. Implements the planner direction n006-d000 exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def _find_closest(df, target_ts, tol_days=7):
    """Return the admissions value at the row closest to target_ts within tol_days, or None."""
    if df.empty:
        return None
    diff = (df["date"] - target_ts).abs()
    mask = diff <= pd.Timedelta(days=tol_days)
    if not mask.any():
        return None
    closest_idx = diff[mask].idxmin()
    return float(df.loc[closest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Keep only observations published by issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if history.empty:
        prediction = 0.0
    else:
        last_date = history["date"].max()
        lag = (target_end_date - last_date).days

        if lag <= 21:
            # Short-lag branch: multiplicative seasonal ratio
            last = float(history.loc[history["date"].idxmax(), "admissions"])

            # Prior-year anchor for the target week
            p_target_date = target_end_date - pd.Timedelta(days=364)
            p_target = _find_closest(history, p_target_date, tol_days=7)

            # Prior-year anchor for the last observed week
            p_last_date = last_date - pd.Timedelta(days=364)
            p_last = _find_closest(history, p_last_date, tol_days=7)

            if last > 0 and p_last is not None and p_last > 0 and p_target is not None:
                factor = min(4.0, max(0.25, p_target / p_last))
                prediction = last * factor
            else:
                prediction = last
        else:
            # Long-lag branch: seasonal naive (same as parent)
            analogue_date = target_end_date - pd.Timedelta(days=364)
            prediction = _find_closest(history, analogue_date, tol_days=7)
            if prediction is None:
                prediction = float(history["admissions"].median())

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```