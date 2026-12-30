

```python
"""
Global persistence forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Use the last available observation (as of the cutoff date) as the point
  forecast for the target week. This is the simplest possible baseline and
  has been shown to outperform more complex seasonal blends on this task.

Rationale:
- Pure persistence (n000) achieved MAE 514.29 across 35 validation origins,
  outperforming the parent n017 (MAE 539.25) which added a long-lag seasonal
  blend. The seasonal blend added net error on the 7 long-lag origins where
  the target is more than 28 days beyond the last observation.

Implementation:
1. Read ./input/task.json to get target_end_date and issue_date.
2. Read ./input/history.csv, parse dates, sort by date.
3. Filter to rows with date <= min(issue_date, target_end_date).
4. If no rows remain, set prediction = 0.0.
5. Otherwise, set prediction = float(last row's admissions).
6. Clamp to [0, inf): if not finite or < 0, set to 0.0.
7. Write {"prediction": prediction} to ./working/prediction.json.

Control check (n036):
- issue_date=2024-11-13, target_end_date=2024-11-23
- cutoff = min(2024-11-13, 2024-11-23) = 2024-11-13
- Last observation with date <= 2024-11-13 is 2024-11-09 with admissions=182
- prediction = 182.0 ✓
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
        prediction = float(df["admissions"].iloc[-1])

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