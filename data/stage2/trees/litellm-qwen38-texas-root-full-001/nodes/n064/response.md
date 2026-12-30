

```python
#!/usr/bin/env python3
"""
Target-local seasonal slope for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Filter rows to date <= issue_date and sort by date.
3. If empty, write 0.
4. Compute A = target_end_date - 364 days.
5. Find analogue = admissions at A (exact first, then nearest within 14 days).
6. Compute denominator_target = A - 14 days.
7. Search rows with dates in [A-21 days, A-7 days], choose the one closest to A-14 days.
   If none found, denominator = None.
8. If analogue is not None and denominator is not None and denominator > 0:
   prediction = recent * analogue / denominator
9. Else if analogue is not None: prediction = analogue
10. Else: prediction = mean of last min(3, n) admissions.
11. Clamp to finite nonnegative.

Applicability: Unlike the parent which aligns the denominator to last_obs_date - 364,
this approach uses a target-local denominator (A - 14 days). For short-lag origins
(last observation close to target), the two approaches are nearly identical. For long-lag
origins (last observation 4-7 months before target), this avoids scaling by an irrelevant
spring-to-fall seasonal change and instead uses the local slope near last year's target date.

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


def find_value_in_window(df, window_start, window_end, target_date):
    """Find the admissions value for the date closest to target_date within [window_start, window_end]."""
    mask = (df["date"] >= window_start) & (df["date"] <= window_end)
    subset = df[mask]
    if len(subset) == 0:
        return None

    date_diff = (subset["date"] - target_date).dt.days.abs()
    min_diff = date_diff.min()
    closest = subset.loc[date_diff == min_diff]
    return float(closest.iloc[0]["admissions"])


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
        # Step 4: A = target_end_date - 364 days
        A = pd.Timestamp(target_end_date - timedelta(days=364))

        # Step 5: Find analogue at A
        analogue = find_value_at_date(df, A, max_diff_days=14)

        # Get recent (last observation)
        recent = float(df.iloc[-1]["admissions"])

        # Step 6: Denominator target = A - 14 days
        denom_target = A - timedelta(days=14)

        # Step 7: Search window [A-21 days, A-7 days] for date closest to A-14 days
        window_start = A - timedelta(days=21)
        window_end = A - timedelta(days=7)
        denominator = find_value_in_window(df, window_start, window_end, denom_target)

        # Step 8-10: Compute prediction
        if analogue is not None and denominator is not None and denominator > 0:
            prediction = recent * analogue / denominator
        elif analogue is not None:
            prediction = analogue
        else:
            last_n = min(3, len(df))
            prediction = float(df["admissions"].tail(last_n).mean())

    # Step 11: Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```