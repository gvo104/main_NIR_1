

```python
"""
Short-lag persistence with EW fallback.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let last_date = max date, y_last = its admissions.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 21: forecast = y_last (persistence).
  7. Otherwise: EW average of last min(12, n) rows with half_life=4.0.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  When the latest released observation is within 3 weeks of target_end_date,
  the last value is the strongest one-week signal (persistence). For longer
  gaps, the EW average provides a more robust level estimate.

Deviation from parent:
  The parent always used the 12-week EW average regardless of the gap between
  the last observation and target_end_date. This implementation switches to
  pure persistence when gap_days <= 21, which is the dominant case in the
  validation set (28 of 35 origins have target_lag_days=14).
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 21:
            forecast = y_last
        else:
            n = min(12, len(df))
            recent = df.tail(n).reset_index(drop=True)
            # i=0 for most recent (last row), i increases going backward
            i = np.arange(n - 1, -1, -1)  # [n-1, n-2, ..., 1, 0]
            half_life = 4.0
            weights = 0.5 ** (i / half_life)
            values = recent["admissions"].values.astype(float)
            forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```