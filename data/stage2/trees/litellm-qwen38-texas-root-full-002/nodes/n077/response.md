

```python
"""
Two-week mean for short-lag, persistence for long-lag.

Mechanism:
- Read task.json for issue_date and target_end_date.
- Read history.csv, parse dates, sort, filter to date <= min(issue_date, target_end_date).
- If no rows remain: prediction = 0.0.
- Compute lag_days = (target_end_date - last_date).days.
- If lag_days <= 28 and n >= 2: prediction = mean of the last 2 admissions values.
- If lag_days <= 28 and n == 1: prediction = the single observation.
- If lag_days > 28: prediction = last observation (persistence fallback).
- Clamp to 0.0 if not finite or negative.

Rationale:
The parent (MAE 529.8) used raw prior-year seasonal values for long-lag origins,
which performed worse than pure persistence (MAE 514.29). The 28 short-lag origins
(14-day lag) dominate the score. Averaging the last two weekly observations for
short-lag origins reduces variance from single-week noise without introducing
trend bias, since no consistent directional trend exists (n002's 6-week trend
underperformed persistence). For long-lag origins, persistence is used as a
simple, low-variance fallback since the prior-year approach added error.

Control check (n077):
- last_date=2024-11-09, last_val=182, second_last=2024-11-02, val=95
- target=2024-11-23, lag_days=14 <= 28, n>=2
- prediction = (182 + 95) / 2 = 138.5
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
        last_date = df["date"].iloc[-1]
        lag_days = (target - last_date).days

        if lag_days <= 28:
            # Short-lag: mean of last 2 observations
            if n >= 2:
                prediction = float(df["admissions"].iloc[-2:].mean())
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: persistence fallback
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