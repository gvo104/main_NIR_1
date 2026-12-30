

```python
#!/usr/bin/env python3
"""
Seasonal-dominant long-lag blend (n025-d000).

Mechanism:
- Read task.json and history.csv. Sort by date, keep only rows with date <= target_end_date.
- If no rows remain, prediction = 0.0.
- Let last be the final row and lag = (target_end_date - last.date).days.
- If lag <= 28: prediction = last.admissions (persistence).
- If lag > 28:
  1. Compute anchor = target_end_date - 365 days.
  2. Find the nearest row to anchor within 14 days (tie-break: earlier date).
  3. If found, seasonal = that row's admissions; otherwise seasonal = last.admissions.
  4. prediction = 0.3 * last_admissions + 0.7 * seasonal.
- Clip prediction to >= 0.

Deviation from parent (n011-d001): The blend weights for the long-lag branch are
changed from 0.9/0.1 (persistence/seasonal) to 0.3/0.7 (persistence/seasonal).
Rationale: when the last observation is 5+ months stale and from a different
season (e.g., April observation used to predict November flu peak), the prior-year
same-period value is a far better predictor of the target week's magnitude.
The 30/70 blend gives seasonal dominance while retaining a small persistence
component to capture year-over-year level shifts.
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
        last_admissions = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Persistence: use last observed value
            prediction = last_admissions
        else:
            # Long lag: 30/70 blend of persistence and prior-year seasonality
            anchor_date = target_end_date - timedelta(days=365)
            distances = (df["date"] - anchor_date).abs()
            min_dist = distances.min()

            if min_dist <= timedelta(days=14):
                # Find all rows at minimum distance, tie by earlier date
                candidates = df[distances == min_dist]
                candidate = candidates.sort_values("date").iloc[0]
                seasonal = candidate["admissions"]
            else:
                # Fallback: no seasonal row found, use persistence for both
                seasonal = last_admissions

            prediction = 0.3 * last_admissions + 0.7 * seasonal

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```