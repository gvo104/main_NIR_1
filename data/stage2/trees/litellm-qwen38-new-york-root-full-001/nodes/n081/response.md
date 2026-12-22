

```python
#!/usr/bin/env python3
"""
Persistence for fresh origins with seasonal anchor fallback for stale origins.

Mechanism:
- When the latest observation is within 28 days of target_end_date (fresh data),
  use simple persistence: prediction equals the admissions value at the most
  recent observation date. This is motivated by the observation that during flu
  season onset, admissions grow rapidly and the latest value is the best single
  predictor. EWMA blending in pre-season low values systematically underestimates.
- When the latest observation is more than 28 days stale, fall back to a
  same-week-last-year seasonal anchor (target_end_date - 364 days), using the
  closest available row within 28 days of the anchor. If no such row exists,
  fall back to the latest value.

Steps:
1. Read task.json for target_end_date; read and sort history.csv by date.
2. If n==0, prediction=0.
3. Compute lag_days = (target_end_date - latest_date).days, clamped to >=0.
4. If lag_days <= 28: prediction = latest_value (persistence).
5. If lag_days > 28: seasonal anchor at target_end_date - 364 days (closest
   row within 28 days), else latest_value.
6. Clamp to finite nonnegative.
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
        df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            n = len(df)
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            if lag_days <= 28:
                # Fresh origin: simple persistence (latest value)
                prediction = latest_val
            else:
                # Stale origin: seasonal anchor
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
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```