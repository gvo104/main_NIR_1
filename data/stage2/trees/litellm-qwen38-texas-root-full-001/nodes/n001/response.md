

```python
"""
Recent Three-Week Average for Texas influenza hospital admissions.

Mechanism: Forecast = max(0, mean of the last 3 published weekly admissions).
When fewer than 3 rows are available, use the mean of all available rows.
This is a short-run persistence baseline that works best when the latest
observation is close to target_end_date (short lag). For long lags it serves
as a stale level fallback.

No material deviation from the selected planner direction.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Compute forecast
    if len(df) == 0:
        prediction = 0.0
    elif len(df) < 3:
        prediction = max(0.0, float(df["admissions"].mean()))
    else:
        prediction = max(0.0, float(df["admissions"].iloc[-3:].mean()))

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```