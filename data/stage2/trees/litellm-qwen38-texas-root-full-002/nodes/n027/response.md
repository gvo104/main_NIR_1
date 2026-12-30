

```python
#!/usr/bin/env python3
"""
Unscaled prior-year seasonal value for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation (short lag):
  Use the last observation value directly (persistence).

- If the gap exceeds 28 days (long lag):
  1. Find the nearest row to (target_end_date - 365 days) within 7 days.
  2. Use its admissions value directly as the prediction (no ratio scaling).
  3. If no row is found within 7 days, fall back to the median of the last min(12, len(df)) rows.

- If history is empty, prediction = 0.0. Clip to nonnegative.

Deviation from parent: The parent used ratio scaling (prior_year_target * last_obs / prior_year_same_period)
in the long-lag branch. This direction removes the ratio entirely, using the prior-year target value
directly. The rationale is that the end-of-season-to-prior-year ratio is a noisy single-point estimate
that does not reliably predict peak-season intensity ratios. The short-lag branch is simplified from
linear trend extrapolation to plain persistence as specified by the direction.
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
            # Long lag: unscaled prior-year seasonal value
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                prediction = float(prior_year_target)
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                prediction = float(df["admissions"].iloc[-n:].median())

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```