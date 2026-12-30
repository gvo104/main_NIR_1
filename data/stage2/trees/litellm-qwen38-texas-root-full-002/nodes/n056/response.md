

```python
#!/usr/bin/env python3
"""
Universal persistence for weekly Texas influenza hospital admissions.

Mechanism:
- Read task.json to get target_end_date.
- Read history.csv, parse dates, sort by date, filter to rows with date <= target_end_date.
- If history is empty after filtering, prediction = 0.0.
- Otherwise, prediction = float(last row admissions value).
- Clip to nonnegative: prediction = max(0.0, prediction).
- Write {"prediction": prediction} to ./working/prediction.json.

No seasonal lookup, no ratio calculation, no branching on lag.

Rationale: The parent (n027) used unscaled prior-year seasonal values for long-lag origins
(target_lag > 28 days). This direction removes that branch entirely. The prior-year November
values (373-534) are far from the actual November 2024 values, while the last observation
(end-of-season spring values ~150) is closer. The n000 persistence baseline achieved MAE 514.3,
which is 15.5 points better than the parent's 529.8. The only difference was the long-lag branch.
"""

import json
import os
from datetime import datetime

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