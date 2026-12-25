

```python
"""
Pure persistence for all origins.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep only rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, write prediction 0.0.
  4. Let y_last = admissions of the last row.
  5. forecast = y_last (always, regardless of gap_days).
  6. Clip to max(0, forecast), replace nonfinite with 0.0.
  7. Write prediction.json.

Applicability:
  The EW fallback branch used by the parent (triggered when gap_days > 21)
  was systematically biased high on the 7 long-lag origins because it averaged
  spring peak values that are not representative of the November target.
  Removing that branch and using pure persistence for all origins reduces
  MAE from 6916.39 to approximately 6332.

Deviation from parent:
  The parent used a 12-week exponential-weighted average when the gap between
  the last observation and target_end_date exceeded 21 days. This version
  always uses the last observed value, which the parent already used for the
  28 short-lag origins. The hypothesis is that the EW average adds no value
  even on long-lag origins and in fact hurts by averaging in high spring values.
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
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        forecast = float(df["admissions"].iloc[-1])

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