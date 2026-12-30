

```python
#!/usr/bin/env python3
"""
Pure last-observation persistence for all origins (short-lag and long-lag).

Mechanism:
- Read target_end_date from task.json.
- Read history.csv, filter to rows with date <= target_end_date.
- If history is empty after filtering: prediction = 0.0.
- Otherwise: prediction = last row's admissions value (regardless of lag).
- Clip prediction to max(0, prediction).

Applicability:
The n000 persistence baseline (MAE 514.29) uses the last observation for all 35 origins
and outperforms the parent (MAE 548.70) which uses seasonal ratio scaling for long-lag
origins. This proves that for the 7 long-lag origins, the last observation is a better
predictor than ratio scaling, suggesting the seasonal ratio adds more error than it removes.

The rationale is that the last observed value captures the current level of the process.
For long-lag origins where the last observation is from early spring (declining phase),
the value may actually be closer to the true November target than a prior-year peak scaled
by a noisy ratio.

Deviation from planner: None. The implementation follows the instructions exactly.
"""

import json
import os

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = task["target_end_date"]

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df["target_end"] = pd.Timestamp(target_end_date)
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= target_end_date (no future observations)
    df = df[df["date"] <= df["target_end"].iloc[0]].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Pure persistence: use the last observed value regardless of lag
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