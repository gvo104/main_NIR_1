

```python
#!/usr/bin/env python3
"""
Universal persistence for weekly Texas influenza hospital admissions.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, prediction = 0.
- Otherwise, prediction = float(admissions of the last row).
- Clip to >= 0 and write finite JSON to ./working/prediction.json.

Rationale:
The last released observation is the best single predictor regardless of lag
distance. For long-lag origins (161-203 day gap), the current spring level is
a better predictor of the upcoming fall than the prior-year same-period value
because flu seasons are largely independent. This eliminates the error the
seasonal naive branch introduces on long-lag origins.

Deviation from parent: Removed the seasonal naive branch entirely. The parent
used seasonal naive for target_lag_days > 28, which degraded MAE from 514.29
(pure persistence) to 529.8 on the 7 long-lag origins.
"""

import json
import os
from datetime import datetime

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Universal persistence: last observation is the prediction
        prediction = float(df["admissions"].iloc[-1])

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```