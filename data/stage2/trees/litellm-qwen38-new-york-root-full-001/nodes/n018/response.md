

```python
#!/usr/bin/env python3
"""
Lag-gated persistence-seasonal forecast.

Mechanism: Input availability creates two regimes. When the latest observation
is within 28 days of target_end_date (fresh data), the current weekly level is
more predictive than a prior-year lookup. When the latest observation is far
older (stale data), the same-week-last-year anchor is less stale than the
latest observation.

Steps:
1. Read task.json for target_end_date and history.csv.
2. Sort by date, filter out nonfinite admissions.
3. If history is empty, prediction = 0.
4. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
5. Compute anchor_date = target_end_date - 364 days.
6. Find the closest history row to anchor_date; if within 28 days, use its
   admissions as anchor_val; otherwise anchor_val = None.
7. If lag_days <= 28: prediction = latest_val (persistence).
   If lag_days > 28: prediction = anchor_val if available, else latest_val.
8. Clamp to finite nonnegative number.

Rationale: The persistence ancestor had MAE 370.457, lower than the parent's
532.714 (seasonal naive). Gating on the computed lag should reduce fresh-origin
errors while retaining seasonal behavior for stale origins.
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
            # Latest observation
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            # Compute anchor date (same week last year: 52 weeks = 364 days)
            anchor_date = target_end_date - pd.Timedelta(days=364)

            # Find closest row to anchor_date
            diffs = (df["date"] - anchor_date).abs()
            idx = diffs.idxmin()
            min_diff = diffs.loc[idx]

            if min_diff <= pd.Timedelta(days=28):
                anchor_val = float(df["admissions"].iloc[idx])
            else:
                anchor_val = None

            # Gate on lag
            if lag_days <= 28:
                prediction = latest_val
            else:
                if anchor_val is not None:
                    prediction = anchor_val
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