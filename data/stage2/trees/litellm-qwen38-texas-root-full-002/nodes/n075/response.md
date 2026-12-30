

```python
"""
Short-lag damped one-step momentum forecast for weekly Texas influenza hospital admissions.

Mechanism:
- For short-lag origins (target_end_date within 28 days of the latest observation),
  the most recent one-week change contains momentum signal. We add 25% of that
  one-step change to the latest value, which captures acceleration/deceleration
  with less overextrapolation than a full 6-week trend.
- For long-lag origins (lag_days > 28) or when fewer than 2 valid observations
  are available, we fall back to pure persistence.

Implementation:
1. Read ./input/task.json to get issue_date, target_end_date.
2. Read ./input/history.csv, parse dates, sort ascending.
3. Filter to rows with date <= min(issue_date, target_end_date).
4. If no rows remain, write prediction 0.0.
5. Let y1 = final admissions (last finite nonnegative value).
6. Let y0 = immediately previous admissions.
7. lag_days = (target_end_date - last_date).days.
8. If lag_days > 28 or y0 is missing/nonfinite/negative: prediction = y1.
9. Otherwise: prediction = y1 + 0.25 * (y1 - y0).
10. Clamp to 0.0 if nonfinite or negative.
11. Write {"prediction": prediction} to ./working/prediction.json.

Control check (n036):
- issue_date=2024-11-13, target_end_date=2024-11-23
- cutoff = min(2024-11-13, 2024-11-23) = 2024-11-13
- Last observation with date <= 2024-11-13: 2024-11-09, admissions=182
- Previous observation: 2024-11-02, admissions=95
- lag_days = (2024-11-23 - 2024-11-09).days = 14 <= 28
- prediction = 182 + 0.25 * (182 - 95) = 182 + 21.75 = 203.75 ✓
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Get the last row
        last_date = df["date"].iloc[-1]
        y1_raw = df["admissions"].iloc[-1]

        # If y1 is nonfinite, walk backwards to find last finite nonnegative
        if not np.isfinite(y1_raw) or y1_raw < 0:
            # Search backwards for a valid value
            y1 = None
            last_valid_date = None
            for i in range(n - 1, -1, -1):
                val = df["admissions"].iloc[i]
                if np.isfinite(val) and val >= 0:
                    y1 = float(val)
                    last_valid_date = df["date"].iloc[i]
                    break
            if y1 is None:
                prediction = 0.0
            else:
                prediction = y1
        else:
            y1 = float(y1_raw)

            # Compute lag in days from last observation to target
            lag_days = (target - last_date).days

            # Check if we have at least 2 valid rows for momentum
            if n < 2 or lag_days > 28:
                # Fallback to persistence
                prediction = y1
            else:
                # Get previous observation
                y0_raw = df["admissions"].iloc[-2]

                if not np.isfinite(y0_raw) or y0_raw < 0:
                    # y0 is invalid, fall back to persistence
                    prediction = y1
                else:
                    y0 = float(y0_raw)
                    delta = y1 - y0
                    prediction = y1 + 0.25 * delta

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```