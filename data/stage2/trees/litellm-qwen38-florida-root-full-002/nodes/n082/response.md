

```python
"""
Short-lag seasonal-drift persistence (n040-d000).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28:
  - Define analog(d) as the row in history nearest to (d - 364 days) within 7 days,
    tie-break to earlier date.
  - tp = analog(target_end_date), ap = analog(last_date)
  - If both tp and ap exist: prediction = last_val + (tp_admissions - ap_admissions)
  - Otherwise: prediction = last_val (persistence fallback)
- If gap > 28:
  - Compute M = target_end_date.month, W = ceil(target_end_date.day / 7)
  - Find all history rows where month == M and week_of_month == W
  - If any exist, prediction = mean of their admissions
  - If no matches, prediction = mean of all history admissions
- If history is empty, output 0.0
- Ensure prediction is finite and nonnegative.

Rationale: For short-lag origins (gap <= 28), the parent uses simple persistence.
This modification adds the prior-year seasonal drift (the change over the 14-day
horizon observed in the previous year) to the latest observation, capturing
within-season movement that persistence discards. The long-lag branch is
unchanged from the parent (multi-year month+week-of-month average).
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def find_analog(df, target_date):
    """
    Find the row in df nearest to (target_date - 364 days) within 7 days.
    Tie-break to earlier date. Returns the row as a Series or None.
    """
    analog_date = target_date - pd.Timedelta(days=364)

    # Compute absolute difference in days from analog_date for each row
    diff = (df["date"] - analog_date).dt.days.abs()

    # Filter to within 7 days
    mask = diff <= 7
    candidates = df[mask]

    if candidates.empty:
        return None

    # Sort by diff, then by date (earlier first for tie-break)
    candidates = candidates.assign(_diff=diff[mask]).sort_values(["_diff", "date"])

    return candidates.iloc[0]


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

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-lag seasonal-drift persistence
        tp = find_analog(df, target_end_date)
        ap = find_analog(df, last_obs_date)

        if tp is not None and ap is not None:
            tp_admissions = float(tp["admissions"])
            ap_admissions = float(ap["admissions"])
            prediction = last_val + (tp_admissions - ap_admissions)
        else:
            prediction = last_val
    else:
        # Long-lag: multi-year month + week-of-month average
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