

```python
#!/usr/bin/env python3
"""
Prior-year target value for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  1. Set prediction = last observed admissions value (persistence).
  2. Clip to nonnegative.

- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find nearest row in history to anchor within 7 days (tie-break: earlier date).
  3. If found: prediction = that row's admissions value (prior_year_target).
  4. Fallback if not found: prediction = last observed value.
  5. Clip to nonnegative.

Applicability: The parent's long-lag branch used a multiplicative ratio
(prior_year_target * last_obs / prior_year_same_period) which introduces noise
when the denominator is small or the ratio is extreme. Using the prior-year
target value directly preserves the seasonal shape assumption while eliminating
the noisy scaling factor. The parent's MAE was 548.70; the pure persistence
baseline is 514.29. The 34.4-point MAE increase across 35 origins implies
~172 extra absolute error per long-lag origin from the ratio. This direction
removes the ratio and uses the prior-year target directly.

Deviation from planner: None. The implementation follows the instructions exactly.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = last_obs
        else:
            # Long lag branch: use prior-year target value directly (no ratio)
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                prediction = float(prior_year_target)
            else:
                # Fallback: last observed value
                prediction = last_obs

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```