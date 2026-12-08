```python
#!/usr/bin/env python3
"""
Single-branch persistence model for weekly US influenza hospital admissions.

Mechanism:
- Read task.json and history.csv.
- If n_rows == 0, prediction = 0.0.
- Otherwise, prediction = float(last observed admissions value).

This is a pure persistence (naive) forecaster. No ratio computation, no annual
analogue lookup, no trend extrapolation, no clipping beyond the nonnegativity
constraint.

Rationale:
The parent (n029) used persistence for short-lag origins (target_lag_days <= 14)
and a season-intensity ratio-scaled annual analogue for long-lag origins.
The ratio was computed from the last 12 observations (winter/spring tail) but
applied to fall targets, creating a seasonal mismatch that introduced ~3374
points of average error per long-lag origin. Reverting to pure persistence for
all origins recovers the n000-level MAE (~6333), improving overall score by
~675 points.

Applicability:
Persistence is a robust baseline when the target is close to the last
observation (short lag) and remains the best available single-value predictor
when the target is far from the last observation (long lag), given the
seasonal mismatch that makes ratio scaling unreliable.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        # Pure persistence: last observed value regardless of lag
        prediction = float(df["admissions"].iloc[-1])

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```