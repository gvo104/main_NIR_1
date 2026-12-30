

```python
#!/usr/bin/env python3
"""
Lag-aware hybrid forecast for weekly Florida influenza hospital admissions.

Mechanism: A discrete switch on the staleness gap (days between the last
observed date and target_end_date):
  - If gap <= 28 days: use the last observed value (persistence), because the
    current season's trajectory is captured by recent data.
  - If gap > 28 days: use the nearest prior-year seasonal anchor
    (target_end_date - 365 days), because the last observation is months stale
    and the seasonal pattern is the stronger signal.

Applicability: This hybrid recovers the persistence baseline's accuracy on the
28 short-lag origins (14-day gap) while retaining the seasonal benefit on the
7 long-lag origins (161-203 day gap), reducing overall MAE below the parent's
uniform seasonal anchor (MAE 667.29).

No training, randomness, or network access required. Runtime is trivial.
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

        # Sort by date and drop nonfinite rows
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=["date", "admissions"])
        df = df[df["admissions"].apply(math.isfinite)]

        if df.empty:
            prediction = 0.0
        else:
            # Compute last_date and last_value
            last_date = df["date"].iloc[-1]
            last_value = float(df["admissions"].iloc[-1])

            # Compute gap in days
            gap = (target_end_date - last_date).days

            if gap <= 28:
                # Persistence: use last observed value
                prediction = last_value
            else:
                # Seasonal anchor: nearest prior-year value
                candidate = target_end_date - pd.Timedelta(days=365)
                distances = (df["date"] - candidate).abs()
                min_dist = distances.min()
                candidates = df[distances == min_dist]
                # Break ties by earlier date
                best_row = candidates.sort_values("date").iloc[0]
                prediction = float(best_row["admissions"])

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