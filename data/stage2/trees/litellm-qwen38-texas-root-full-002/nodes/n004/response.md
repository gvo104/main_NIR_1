

```python
#!/usr/bin/env python3
"""
Last-value persistence for short lag, prior-year seasonal for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the most recent observed admission value (persistence / last value).
  This captures the current level more accurately than a 3-week mean,
  especially during trends (surges or declines).
- If the gap exceeds 28 days, fall back to the nearest prior-year observation
  (within 7 days of target_end_date - 365), tie broken by earlier date;
  if none exists, use median of last 12 rows, or median of all rows as last resort.
- Output is clipped to be nonnegative.

Applicability: Effective when recent data is available (short lag <= 28 days).
For long lags, relies on seasonal recurrence from the prior year.

Deviation from parent: Replaced the 3-week mean in the short-lag branch with
the single last observed value, per the planner direction n001-d000.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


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
            # Main mechanism: last observed value (persistence)
            prediction = df["admissions"].iloc[-1]
        else:
            # Fallback: nearest released value to target_end_date - 365 within 7 days
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=7):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                # Median of last 12 rows if available, else median of all rows
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```