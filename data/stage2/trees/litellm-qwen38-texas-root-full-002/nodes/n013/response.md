

```python
#!/usr/bin/env python3
"""
Seasonal naive for long-lag forecasting of weekly Texas influenza hospital admissions.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the mean of the last 3 weeks' admissions (captures recent level/trend).
- If the gap exceeds 28 days (long lag):
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row in history to anchor within 7 days.
  3. If found, prediction = that row's admissions value (seasonal naive).
  4. Fallback if not found: median of the last min(12, len(df)) rows.
  5. Fallback if fewer than 3 rows: median of all.
  6. Clip to nonnegative.

Rationale: The parent's ratio scaling (prior_year_target * last_obs / prior_year_same)
amplifies noise because flu seasons are largely independent; a strong or weak
spring does not reliably predict the next fall's intensity. Using the prior-year
target value directly (seasonal naive) provides a stable anchor at the same
calendar period without introducing a noisy multiplicative factor, reducing MAE
on the long-lag origins.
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
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: mean of last 3 admissions
            n = min(3, len(df))
            prediction = df["admissions"].iloc[-n:].mean()
        else:
            # Long lag branch: seasonal naive
            anchor_target = target_end_date - timedelta(days=365)
            prior_year_target = find_nearest_value(df, anchor_target, max_days=7)

            if prior_year_target is not None:
                prediction = float(prior_year_target)
            else:
                # Fallback: median of last min(12, len(df)) rows
                n = min(12, len(df))
                if n >= 3:
                    prediction = df["admissions"].iloc[-n:].median()
                else:
                    prediction = df["admissions"].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```