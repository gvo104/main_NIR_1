

```python
#!/usr/bin/env python3
"""
Additive Last-Year Seasonal Residual for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Sort by date and keep rows with date <= issue_date.
3. Let recent_date and recent be the last row's date and admissions value.
4. Find A = admissions at target_end_date - 364 days (last year's target analogue).
5. Find R = admissions at recent_date - 364 days (last year's recent counterpart).
   Search strategy: exact date first, then nearest within 7 days, then within 14 days;
   break ties by earliest date.
6. Prediction formula:
   - If both A and R available: prediction = A + (recent - R)
   - If A available but R missing: prediction = A
   - If R available but A missing: prediction = recent
   - If neither available: prediction = mean of last 3 observations
7. Clamp to finite nonnegative.

Applicability: The additive residual A + (recent - R) captures the absolute seasonal
change observed last year between the recent counterpart and the target analogue,
and adds it to the current recent level. This is more stable than a multiplicative
ratio when current levels are very low (avoiding over-scaling) and produces forecasts
that change with the target season rather than just repeating a current-level estimate.

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """
    Find the admissions value at target_date using a tiered search:
    1. Exact date match
    2. Nearest within 7 days
    3. Nearest within 14 days
    Break ties by earliest date.
    """
    # Tier 1: exact match
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    # Tier 2: nearest within 7 days
    date_diff = (df["date"] - target_date).dt.days.abs()
    mask7 = date_diff <= 7
    if mask7.any():
        min_diff = date_diff[mask7].min()
        candidates = df.loc[date_diff[mask7] == min_diff]
        # Break ties by earliest date
        candidates = candidates.sort_values("date")
        return float(candidates.iloc[0]["admissions"])

    # Tier 3: nearest within 14 days
    mask14 = date_diff <= max_diff_days
    if mask14.any():
        min_diff = date_diff[mask14].min()
        candidates = df.loc[date_diff[mask14] == min_diff]
        # Break ties by earliest date
        candidates = candidates.sort_values("date")
        return float(candidates.iloc[0]["admissions"])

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
        # Get the most recent observation
        recent_date = df.iloc[-1]["date"]
        recent = float(df.iloc[-1]["admissions"])

        # Compute target analogue date: target_end_date - 364 days
        d_a = pd.Timestamp(target_end_date - timedelta(days=364))
        # Compute recent counterpart date: recent_date - 364 days
        d_r = pd.Timestamp(recent_date - timedelta(days=364))

        # Find A (target's last-year analogue)
        A = find_value_at_date(df, d_a, max_diff_days=14)
        # Find R (recent's last-year counterpart)
        R = find_value_at_date(df, d_r, max_diff_days=14)

        # Apply additive seasonal residual formula
        if A is not None and R is not None:
            prediction = A + (recent - R)
        elif A is not None:
            prediction = A
        elif R is not None:
            prediction = recent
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