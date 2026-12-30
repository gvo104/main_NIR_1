

```python
"""
364-day annual analogue for long-gap origins, with persistence for short-gap origins.

Mechanism:
1. Read task.json to get target_end_date. Read history.csv.
2. Compute gap = (target_end_date - last_observation_date).days.
3. If gap <= 28: prediction = last observation's admissions value (persistence).
4. If gap > 28: compute analogue_date = target_end_date - 364 days. Find the history row
   whose date is closest to analogue_date (within ±7 days). If found, prediction = that
   row's admissions. If no row within ±7 days, fall back to month/week-of-month matching
   (same as parent). If no match at all, use overall mean.
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback: if history is empty, output 0.0.

This approach captures the exact seasonal phase from the previous year (preserving
day-of-week via 364-day offset), which is a cleaner signal than averaging all
same-month/same-week-of-month rows across years that may reflect very different
flu seasons.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Annual analogue branch
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to analogue_date within ±7 days
        date_diff = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diff.idxmin()
        min_diff = date_diff.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=7):
            prediction = float(df["admissions"].loc[min_diff_idx])
        else:
            # Fallback: month/week-of-month matching (same as parent)
            M = target_end_date.month
            W = week_of_month(target_end_date.day)

            df["month"] = df["date"].dt.month
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean
                prediction = float(df["admissions"].mean())

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```