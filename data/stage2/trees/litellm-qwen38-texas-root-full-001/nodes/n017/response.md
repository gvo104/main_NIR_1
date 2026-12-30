

```python
#!/usr/bin/env python3
"""
Seasonal Window Mean around 52-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. Instead of averaging across
different flu seasons (which introduces bias when peak intensities differ), we
average across adjacent weeks within the same season to reduce week-to-week noise.

Steps:
1. Compute d0 = target_end_date - 364 days (the 52-week analogue date).
2. Find all history rows whose dates fall within ±14 days of d0 (inclusive).
3. If at least one row is found, prediction = mean of their admissions values.
4. If no rows found in ±14 days, expand the window to ±21 days and repeat.
5. If still no rows found, fallback to the mean of the last 4 observations (or fewer).
6. If history is empty, predict 0.
7. Clamp prediction to be finite and nonnegative.

Applicability: Best when the history contains observations from the same season
approximately one year prior to the target date. The ±14-day window captures
2-3 adjacent weeks from the same seasonal period, providing a more stable
estimate than a single-week analogue while avoiding cross-year intensity mismatch.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Try ±14-day window first
        date_diff = (df["date"] - d0).dt.days.abs()
        mask_14 = date_diff <= 14

        if mask_14.any():
            prediction = float(df.loc[mask_14, "admissions"].mean())
        else:
            # Expand to ±21-day window
            mask_21 = date_diff <= 21
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].mean())
            else:
                # Fallback: mean of last 4 observations (or fewer)
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```