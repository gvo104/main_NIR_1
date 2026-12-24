

```python
#!/usr/bin/env python3
"""
Short-Gap Three-Week Median Persistence for weekly California influenza hospital admissions.

Mechanism:
- Read history sorted by date, filter to rows with date <= issue_date.
- Compute gap_days = (target_end_date - last_observed_date).days.
- If gap_days <= 28 and n >= 3: forecast = median of the last three admissions values.
- Otherwise: forecast = last observed admissions value (pure persistence fallback).
- Clip to nonnegative, ensure finiteness.

Rationale:
On short-gap origins (gap <= 28 days), the most recent week can be noisy
due to week-to-week reversals (e.g., 130 -> 89 -> 142). The median of the
last three values damps a single-week spike or dip while remaining close
to the current level. On long-gap origins (gap > 28 days), the last
observation may already be stale, and the median of three stale values
offers no advantage over pure persistence, so we fall back to the last
value. The parent (pure persistence all origins) achieved MAE 525.77;
this modification targets only the short-gap subset where noise damping
should reduce error.

Deviation from instructions: None. The implementation follows the
selected direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    os.makedirs("./working", exist_ok=True)

    # Read and parse history
    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Read task metadata
    with open(task_path, "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Keep only rows with date <= issue_date (defensive; should already hold)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    n = len(df)

    if n == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = df["admissions"].iloc[-1]

        # Handle NaN/Inf in last_value
        if not np.isfinite(last_value):
            last_value = 0.0

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and n >= 3:
            # Median of last three admissions values
            last_three = df["admissions"].iloc[-3:].values.astype(float)
            # Replace any NaN/Inf with 0 before computing median
            last_three = np.where(np.isfinite(last_three), last_three, 0.0)
            forecast = float(np.median(last_three))
        else:
            forecast = float(last_value)

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```