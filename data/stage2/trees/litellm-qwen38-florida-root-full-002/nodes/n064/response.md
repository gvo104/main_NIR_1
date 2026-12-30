

```python
#!/usr/bin/env python3
"""
High-alpha exponential smoothing (alpha=0.9) for short-lag origins, persistence for long-lag origins.

Mechanism:
  - Compute the staleness gap (days between last observed date and target_end_date).
  - If gap > 28: use the last observed value (persistence).
  - If gap <= 28: apply simple exponential smoothing with alpha=0.9 over all
    observations in chronological order. The smoothed level S at the last
    observation is the forecast.

Rationale:
  Pure persistence achieves MAE ~408 while the parent's alpha=0.5 ES achieves
  ~551. The short-lag origins dominate the MAE, and alpha=0.5 systematically
  under-weights the most recent observation. With alpha=0.9, the effective
  memory is ~1.1 weeks, making the forecast nearly equal to the last observed
  value with minimal smoothing. This should track the persistence baseline
  closely while retaining a small degree of smoothing.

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
                # Simple exponential smoothing with alpha=0.9
                alpha = 0.9
                values = df["admissions"].values
                S = float(values[0])
                for t in range(1, len(values)):
                    S = alpha * float(values[t]) + (1.0 - alpha) * S
                prediction = S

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