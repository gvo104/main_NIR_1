

```python
#!/usr/bin/env python3
"""
52-Week Analogue with 14-Day Tolerance for weekly Texas influenza hospital admissions.

Mechanism: The dominant predictor is the single 52-week seasonal analogue.
We compute d0 = target_end_date - 364 days (exactly 52 weeks) and find the
history row whose date is closest to d0 within 14 days (absolute calendar
difference). Its admissions value is the prediction.

Fallback: If no row exists within 14 days of d0, we use the mean of the last
4 observations (or fewer if less than 4 rows exist). If history is empty,
predict 0.

Applicability: Best when the history contains at least one prior year of
observations around the same calendar period. The 14-day tolerance is
generous enough to handle the sparse weekly data (where gaps of up to 7 days
can occur) while still anchoring to the correct point in the seasonal cycle.

Material deviation: None. This implements the planner instructions exactly,
reverting from the parent's dual-analogue 7-day approach back to the
single-analogue 14-day approach that previously achieved lower MAE (470.77
vs 739.03).
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_analogue_value(df, target_date, tolerance_days=14):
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

        v1 = find_analogue_value(df, d0, tolerance_days=14)

        if v1 is not None:
            prediction = v1
        else:
            # Fallback: mean of last 4 observations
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