

```python
#!/usr/bin/env python3
"""
Multi-Season Analogue Average for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. We compute two analogue dates:
- d0 = target_end_date - 364 days (52-week / 1-year analogue)
- d1 = target_end_date - 728 days (104-week / 2-year analogue)

For each analogue date, we find the history row at exactly that date or the closest
row within 7 days. If both values are found, we average them to reduce variance
from year-to-year intensity fluctuations. If only one is found, we use that value.
Fallback: mean of last 3 observations if neither analogue is found.
Final fallback: 0 if history is empty.

Applicability: Best when the history spans at least one full year prior to the
target date. The 7-day tolerance is tighter than the parent's 14-day tolerance,
reducing the chance of matching a row from a different part of the seasonal curve.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=7):
    """Find the admissions value at target_date or nearest within tolerance_days.
    
    Returns the float value if found, None otherwise.
    """
    # Look for exact date match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Find closest row within tolerance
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
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        # Compute the 104-week analogue date (728 days = exactly 104 weeks)
        d1 = pd.Timestamp(target_end_date - timedelta(days=728))

        v1 = find_analogue_value(df, d0, tolerance_days=7)
        v2 = find_analogue_value(df, d1, tolerance_days=7)

        if v1 is not None and v2 is not None:
            prediction = (v1 + v2) / 2.0
        elif v1 is not None:
            prediction = v1
        elif v2 is not None:
            prediction = v2
        else:
            # Fallback: mean of last 3 observations
            last_n = min(3, len(df))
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