

```python
"""
Pure persistence forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, parse dates, sort by date, filter to rows where
  date <= min(issue_date, target_end_date).
- If no rows remain, prediction = 0.0.
- Otherwise, prediction = float(last row admissions value).
- If prediction is not finite or negative, clamp to 0.0.
- Write {"prediction": prediction} to ./working/prediction.json.

Rationale:
The ancestor path shows n000 with MAE 514.29 using persistence for all 35
origins, while n037 with MAE 529.8 uses persistence for the 28 short-lag
origins and raw prior-year for the 7 long-lag origins. Since the 28 short-lag
origins share the same method in both, the entire 15.5-point MAE difference
comes from the 7 long-lag origins where raw prior-year is worse than
persistence on average. Removing the seasonal branch and using the last
observation for all origins should reduce MAE to approximately 514.29.

Control check (n076):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prediction = 150.0 (the last observation, not the prior-year value of 373)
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