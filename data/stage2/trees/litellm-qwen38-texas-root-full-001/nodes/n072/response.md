

```python
#!/usr/bin/env python3
"""
52-Week Seasonal Analogue for all origins (weekly Texas influenza hospital admissions).

Mechanism: Compute d0 = target_end_date - 364 days. Find the history row whose
date is closest to d0 within a 14-day tolerance; use its admissions value as
the prediction. If no row within tolerance exists, fall back to the mean of
the last 4 observations. If fewer than 1 row exists, prediction = 0.

Applicability: The seasonal pattern (same time last year) is the dominant
signal in weekly flu admissions. This approach avoids the overfitting risk of
short-horizon trend extrapolation that degraded the parent's performance on
short-lag origins.

Material deviation: None. Implements the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
    """Find the admissions value at target_date or nearest within tolerance_days."""
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= tolerance_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])
    return None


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
        # 52-week seasonal analogue: target_end_date - 364 days
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        v1 = find_analogue_value(df, d0, tolerance_days=14)

        if v1 is not None:
            prediction = v1
        else:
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