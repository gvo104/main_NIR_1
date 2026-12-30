

```python
#!/usr/bin/env python3
"""
Two-point weighted average for short-lag origins, persistence for long-lag origins.

Mechanism:
  - Compute the staleness gap (days between last observed date and target_end_date).
  - If gap > 28: use the last observed value (persistence). With a large gap,
    the last observation is stale and the seasonal anchor is unreliable, so
    persistence is the safest fallback.
  - If gap <= 28: use a fixed weighted average of the last two observations:
    0.7 * last_value + 0.3 * second_last_value. This captures the current
    trajectory while providing minimal noise damping. Unlike exponential
    smoothing which uses all history with geometric decay, this uses exactly
    2 points with fixed weights, making it more responsive to regime changes
    in the current season.

Applicability: For short-lag origins (14-day gap typical), the two-point blend
is more responsive than the parent's ES(alpha=0.5) which over-smooths when
the last value is a genuine level shift rather than a spike. The 0.7 weight
on the most recent observation keeps the forecast close to the current level
while the 0.3 weight on the prior observation provides a small stabilizing
effect.

Deviation from direction: None. Implemented exactly as specified.
"""

import json
import os
import math
import pandas as pd


def main():
    # Read input
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    if os.path.exists(history_path):
        df = pd.read_csv(history_path)
    else:
        df = pd.DataFrame(columns=["date", "admissions"])

    # Fallback: if history is empty or missing admissions column, output 0
    if df.empty or "admissions" not in df.columns:
        prediction = 0.0
    else:
        # Parse dates and coerce admissions to float
        df["date"] = pd.to_datetime(df["date"])
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")

        # Sort by date and drop non-finite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        elif len(df) == 1:
            prediction = float(df["admissions"].iloc[0])
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap > 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Two-point weighted average: 0.7 * last + 0.3 * second_last
                second_last_value = float(df["admissions"].iloc[-2])
                prediction = 0.7 * last_value + 0.3 * second_last_value

            # Clip to nonnegative
            prediction = max(0.0, prediction)

    # Ensure it's finite
    if not math.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```