

```python
#!/usr/bin/env python3
"""
Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.

Mechanism: The primary signal combines annual seasonality with current-season intensity.
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute d1 = d0 - 14 days (one week before the analogue).
3. Find the 'analogue' value at d0 (exact match or nearest within 14 days).
4. Find the 'pre_analogue' value at d1 (exact match or nearest within 14 days).
5. Let 'recent' = the admissions value of the last row in the filtered history.
6. If pre_analogue > 0 and both are found: prediction = recent * (analogue / pre_analogue).
   This scales the current observation by the seasonal slope from the previous year.
7. Fallback (if pre_analogue is 0/missing or analogue is missing): use parent logic
   (analogue if found, else closest within 14 days of d0, else mean of last 3, else 0).

Applicability: Best when the current season is tracking at a different intensity than
the previous year. The ratio captures the expected seasonal progression (rising/falling)
while anchoring to the current season's actual level.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    # Exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Nearest within max_diff_days
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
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
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])

        # Primary mechanism: seasonal ratio scaling
        if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
            ratio = analogue / pre_analogue
            prediction = recent * ratio
        else:
            # Fallback: parent logic
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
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