

```python
"""
Last-observation persistence for Texas influenza hospital admissions.

Mechanism: Forecast = max(0, admissions of the last published weekly observation
on or before issue_date). This is the simplest possible persistence baseline.

Rationale: During volatile flu seasons, the most recent observation captures the
current level better than a multi-week average that mixes in stale values.
The parent (3-week average) scored MAE 672.89; the n000 persistence baseline
scored 514.29, suggesting that using only the latest value is superior.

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

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Compute forecast: last observation persistence
    if len(df) == 0:
        prediction = 0.0
    else:
        # Walk backward from the last row to find a non-NaN value
        prediction = None
        for i in range(len(df) - 1, -1, -1):
            val = df["admissions"].iloc[i]
            if pd.notna(val):
                prediction = max(0.0, float(val))
                break

        if prediction is None:
            prediction = 0.0

    # Ensure finite nonnegative
    if not pd.notna(prediction) or prediction < 0 or prediction != prediction:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```