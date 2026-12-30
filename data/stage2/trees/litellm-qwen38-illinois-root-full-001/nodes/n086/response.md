

```python
"""
Lag-conditional persistence and seasonal anchor.

Mechanism:
1. Read task.json (issue_date, target_end_date) and history.csv (date, admissions).
2. Filter history to date <= issue_date. If empty, write 0.0.
3. Compute gap = (target_end_date - last_date).days.
4. If gap <= 14: prediction = last observation value (persistence).
5. If gap > 14: find the value at (target_end_date - 364 days) using
   nearest-within-3-days tolerance over all history dates. If found,
   prediction = that value. If not found, prediction = last observation.
6. Clamp prediction to >= 0.

Applicability: The 7 long-lag origins (gap 161-203 days) dominate aggregate
MAE because the last observation is from peak season (Mar-Apr) while targets
fall in November. Routing long-lag origins to the previous-year same-week
value should reduce their per-origin error from ~1000+ to a small value,
while the 28 short-lag origins retain the already-strong persistence forecast
(MAE 275 baseline). The parent's complex Ridge model (MAE 433) overfits and
performs worse than the simple baseline, so this direction strips away
complexity and uses only the two most informative signals.

Deviation: None from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Handle edge case: empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    # Compute gap in days
    gap = (target_end_date - last_date).days

    if gap <= 14:
        # Short-lag branch: persistence (last observation)
        prediction = last_val
    else:
        # Long-lag branch: previous-year same-week value
        target_364 = target_end_date - pd.Timedelta(days=364)
        # Find nearest date within 3 days of target_364
        diffs = (df["date"] - target_364).abs()
        min_diff_idx = diffs.idxmin()
        if diffs.loc[min_diff_idx].days <= 3:
            prediction = float(df["admissions"].iloc[min_diff_idx])
        else:
            # Fallback: no seasonal anchor found, use last observation
            prediction = last_val

    # Clamp to nonnegative and ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```