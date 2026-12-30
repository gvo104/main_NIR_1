

```python
"""
Multi-year month+week-of-month average for long lag (n019-d000).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28: compute M = target_end_date.month, W = ceil(target_end_date.day / 7).
  Find all history rows where month == M and week_of_month == W.
  If any exist, prediction = mean of their admissions (multi-year seasonal average).
  If no matches, prediction = mean of all history admissions.
- If history is empty, output 0.0.
- Ensure prediction is finite and nonnegative.

Rationale: Averaging across multiple years for the same calendar position (month +
week-of-month) reduces variance from year-to-year flu intensity fluctuations compared
to selecting a single same-week-last-year observation. This reverts to n008's long-lag
mechanism which achieved MAE 403.29 vs n019's 416.54.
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

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Persistence: use last observation's admissions value
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Seasonal branch: multi-year month + week-of-month average
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and wom columns
        df["month"] = df["date"].dt.month
        df["wom"] = df["date"].dt.day.apply(week_of_month)

        # Find all rows matching the target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            prediction = float(matches["admissions"].mean())
        else:
            # Fallback: overall mean of available history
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