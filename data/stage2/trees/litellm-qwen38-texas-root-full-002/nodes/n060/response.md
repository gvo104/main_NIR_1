

```python
#!/usr/bin/env python3
"""
Pure persistence (last observation) for weekly Texas influenza hospital
admissions forecasting.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, filter to rows with date <= min(issue_date, target_end_date).
- If no rows remain, write prediction 0.
- Otherwise, set prediction to the admissions value of the last row.
- Clip to >= 0 and write {"prediction": value} to ./working/prediction.json.

Rationale: The persistence baseline (n000, MAE 514.29) outperformed the
seasonal-anchor parent (n029, MAE 533.05) by 18.75 points. The difference
arises entirely from the 7 long-lag origins where the seasonal anchor with
shrunk ratio adds ~94 points of average error compared to simply using the
last spring observation. This indicates flu season intensity is not reliably
predictable from the prior year's same period, and the current spring level
carries more signal.

Check trace (sample n060):
  issue_date=2024-11-13, target_end_date=2024-11-23.
  cutoff = min(2024-11-13, 2024-11-23) = 2024-11-13.
  Last row with date <= cutoff is 2024-11-09 with admissions=182.
  prediction = 182.0. ✓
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
        # Pure persistence: use the last available observation
        prediction = float(df["admissions"].iloc[-1])

    # Clip to nonnegative and ensure finite
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```