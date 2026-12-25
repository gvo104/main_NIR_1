

```python
#!/usr/bin/env python3
"""
Seasonal naive: same week last year lookup.

Mechanism: Compute target_last_year = target_end_date - 364 days (exactly 52 weeks).
Find the row in history whose date is closest to target_last_year and use its
admissions value as the forecast. Clamp to >= 0.

Rationale: The parent's linear trend extrapolation (MAE 392.84) underperforms
the persistence baseline (370.46), indicating that short-window OLS extrapolation
is unreliable for this series. The dominant signal in weekly flu admissions is
the annual seasonal cycle. A same-week-last-year lookup captures this directly
without fitting a potentially misleading slope. Since the series is weekly with
Saturday dates, 364 days (52 weeks) aligns to the same weekday, making the
lookup exact when the date is present in history.

Fallback: If history has zero rows, prediction = 0.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Same week last year: exactly 52 weeks = 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to target_last_year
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