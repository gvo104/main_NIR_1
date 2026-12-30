

```python
"""
Pure persistence for all lags — Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, filter to dates <= issue_date, sort by date.
- Find the last row with a non-NaN admissions value (v0).
- If no valid row exists, predict 0.
- Otherwise predict max(0, v0).

Rationale:
The parent (n025) used a 50/50 blend of the last observation and a prior-year
seasonal anchor for long-lag origins (gap > 21 days). On the 7 long-lag origins,
the 2024 flu season was milder than 2023, making the anchor systematically too
high and increasing MAE by ~4.5 points over the pure-persistence baseline (n004).
Removing the blend entirely recovers the n004 baseline of 514.29 MAE.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find the last row with a non-NaN admissions value
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            v0 = float(val)
            break

    if v0 is None:
        prediction = 0.0
    else:
        prediction = max(0.0, v0)

    # Ensure finite nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```