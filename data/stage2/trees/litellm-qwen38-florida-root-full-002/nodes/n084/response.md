

```python
"""
Multi-year month-week-of-month seasonal for long lag (n041-d000).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28:
    M = target_end_date.month, W = ceil(target_end_date.day / 7)
    Filter history to rows where month == M and week_of_month == W.
    If count > 0: prediction = mean of those admissions.
    This uses multi-year averaging of the same month and week-of-month,
    which provides a more stable seasonal estimate than single-year
    same-month averaging, reducing year-to-year flu intensity variation.
    Fallback: if no rows match, use overall mean of df['admissions'].
- If history is empty: prediction = 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent (n041, MAE 420.44) used single-year
same-month average for long lag, which regressed by 17.15 MAE compared to
n008's multi-year seasonal component (MAE 403.29). This implementation
restores the multi-year approach by averaging across all years that have
observations for the same month and week-of-month, smoothing over years
with different peak intensities. This is more robust when predicting
161-203 days ahead where the most recent year's seasonal pattern may not
yet be fully observed.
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

        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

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