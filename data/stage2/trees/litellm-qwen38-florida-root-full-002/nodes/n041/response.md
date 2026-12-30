

```python
"""
Same-month-last-year average for long lag (n019-d001).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28:
    M = target_end_date.month, Y = target_end_date.year - 1
    Filter history to rows where month == M and year == Y.
    If count > 0: prediction = mean of those admissions.
    This captures the most recent year's seasonal intensity using multiple
    data points (more robust than a single week) while remaining current
    (more responsive than multi-year averaging).
    Fallback: if no observations in that month/year, use multi-year
    month + week-of-month average. If still no match, use overall mean.
- If history is empty: prediction = 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent selects the single closest observation to
(target_end_date - 364 days) within a ±21-day window. This implementation
averages ALL observations from the same calendar month in the previous year,
which is more robust to weekly noise and better captures the overall seasonal
level when flu intensity shifts between consecutive seasons.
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
        # Seasonal branch: same-month-last-year average
        M = target_end_date.month
        Y = target_end_date.year - 1

        # Filter to rows where month == M and year == Y
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year

        same_month_last_year = df[(df["month"] == M) & (df["year"] == Y)]

        if len(same_month_last_year) > 0:
            # Average all observations from that month in the previous year
            prediction = float(same_month_last_year["admissions"].mean())
        else:
            # Fallback: multi-year month + week-of-month average
            W = week_of_month(target_end_date.day)
            df["dom"] = df["date"].dt.day
            df["wom"] = df["dom"].apply(week_of_month)

            matches = df[(df["month"] == M) & (df["wom"] == W)]

            if len(matches) > 0:
                prediction = float(matches["admissions"].mean())
            else:
                # Further fallback: overall mean of available history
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