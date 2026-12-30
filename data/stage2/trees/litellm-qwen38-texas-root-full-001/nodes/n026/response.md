

```python
"""
Pure persistence for all origins in Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv and filter to rows with date <= issue_date.
- If no rows remain, prediction = 0.0.
- Otherwise, prediction = max(0.0, float(last row admissions)).
- No seasonal lookup, no lag-based branching.

Rationale:
The parent (n012) used a 60/40 seasonal blend for long-lag origins (>28 days),
which added ~34 units of error per origin on those 7 origins (MAE 521.01 vs
n000 baseline 514.29). The 28 short-lag origins were identical in both. Removing
the blend and using pure last-observation persistence for all origins eliminates
the systematic over-prediction from the seasonal component.

Deviation from parent:
Removed the seasonal blend branch entirely. All origins now use the last
published observation as the point forecast.
"""

import json
import os

import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no rows, prediction = 0.0
    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_admissions = float(df["admissions"].iloc[-1])
        prediction = max(0.0, last_obs_admissions)

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```