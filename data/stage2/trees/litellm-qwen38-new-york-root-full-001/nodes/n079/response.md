

```python
#!/usr/bin/env python3
"""
2-week trailing mean for fresh origins.

Mechanism: When the latest observation is within 28 days of target_end_date
(fresh data), a 2-week trailing mean is used. This provides mild noise
reduction without the severe lag introduced by a 4-week window. During
low-activity periods it smooths single-week spikes; during active seasonal
transitions it stays closer to the current level than a 4-week average,
reducing systematic under-forecast during ramps.

When the latest observation is stale (lag > 28 days), the same-week-last-year
anchor (target_end_date - 364 days) is used, falling back to the latest value
if no anchor row is within 28 days.

Steps:
1. Read task.json for target_end_date; read history.csv, sort by date,
   filter nonfinite admissions.
2. If n == 0, prediction = 0.
3. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
4. If lag_days <= 28: prediction = mean of the last min(2, n) observations.
5. If lag_days > 28: anchor_date = target_end_date - 364 days; find closest
   row within 28 days; use its value, else latest value.
6. Clamp to finite nonnegative. Write to ./working/prediction.json.

Deviation from parent: The parent used a 4-week trailing mean for fresh
origins, which during a ramp (e.g., values 5, 7, 15, 55) yields 20.5, far
below the latest value of 55. A 2-week mean of (15+55)/2 = 35 is intermediate
and less likely to systematically under-predict during a seasonal ramp.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter out nonfinite admissions
        df = df[df["admissions"].apply(lambda x: np.isfinite(x))].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            n = len(df)
            # Latest observation
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            if lag_days <= 28:
                # Fresh: use 2-week trailing mean
                k = min(2, n)
                prediction = float(df["admissions"].iloc[-k:].mean())
            else:
                # Stale: use same-week-last-year anchor
                anchor_date = target_end_date - pd.Timedelta(days=364)

                diffs = (df["date"] - anchor_date).abs()
                idx = diffs.idxmin()
                min_diff = diffs.loc[idx]

                if min_diff <= pd.Timedelta(days=28):
                    prediction = float(df["admissions"].iloc[idx])
                else:
                    prediction = latest_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```