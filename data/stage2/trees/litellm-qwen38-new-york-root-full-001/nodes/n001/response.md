

```python
"""
Persistence forecast with seasonal-naive fallback for weekly NY influenza admissions.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days,
    use the last observed value (persistence).
  - Otherwise, fall back to seasonal naive: find the observation whose date is
    closest to (target_end_date - 364 days) and use its value.
  - Clamp to max(0, prediction).

Applicability:
  - Short gaps (<= 28 days): the last observation reflects the current state
    of the season and is a reasonable one-week-ahead forecast.
  - Long gaps (> 28 days): the last observation is from a different seasonal
    phase, so we anchor to the same calendar period last year.
"""

import json
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    last_val = df["admissions"].iloc[-1]

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Persistence: last observed value is the best single estimate
        prediction = float(last_val)
    else:
        # Seasonal naive fallback: find observation closest to same date last year
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```