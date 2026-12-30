

```python
#!/usr/bin/env python3
"""
Wider seasonal window with persistence fallback for long lag.

Mechanism:
- If the target end date is within 28 days of the latest observation,
  forecast the most recent observed admission value (persistence / last value).
- If the gap exceeds 28 days:
  1. Compute anchor = target_end_date - 365 days.
  2. Find all rows in df whose date is within 14 days of anchor.
  3. If at least one exists, select the one closest to anchor (tie-break: earlier date);
     prediction = that row's admissions value.
  4. Fallback: if no row is within 14 days of anchor, prediction = last_value (persistence).
- Output is clipped to nonnegative.

Deviation from parent:
- Expanded the prior-year search window from 7 to 14 days to find valid seasonal
  matches for long-lag origins where the exact prior-year week is missing from
  the released history.
- Replaced the median-of-last-12 fallback with persistence (last value) to avoid
  using data from a different season (e.g., peak-season values of 200-300+ when
  the target is in off-season with values near 0-50).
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
            # Long lag: find nearest prior-year observation within 14 days
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                prediction = candidate["admissions"]
            else:
                # Fallback: persistence (last value)
                prediction = df["admissions"].iloc[-1]

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```