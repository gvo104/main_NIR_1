

```python
#!/usr/bin/env python3
"""
Recent median for long-lag weekly Texas influenza hospital admissions forecasting.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, filter to rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Compute target_lag_days = (target_end_date - last_date).days.
- If target_lag_days <= 28: prediction = float(admissions of the last row) (persistence).
- If target_lag_days > 28: take the last min(6, len(df)) rows, compute the median
  of their admissions values, and use that as the prediction.
- Clip to >= 0 and write finite JSON.

Fallback: If fewer than 2 rows exist, use the single available observation.
If zero rows, prediction = 0.0.

Rationale: For long-lag origins, the last observation often sits at the tail of a
declining spring season and underestimates the upcoming fall level. The median of
the last 6 weekly observations captures a more representative recent level that is
less sensitive to the terminal decline.
"""

import json
import os
from datetime import datetime

import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long lag: median of last min(6, len(df)) rows
            n = min(6, len(df))
            prediction = float(df["admissions"].iloc[-n:].median())

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```