

```python
"""
Seasonal-blend persistence for short lag (n041-d001).

Mechanism:
- Compute gap = (target_end_date - last_obs_date).days
- If gap <= 28 (short lag):
    Find the observation in history whose date is closest to (target_end_date - 364 days).
    If the closest observation is within 21 days of that reference date:
        swly = its admissions value
        prediction = 0.5 * last_obs + 0.5 * swly
    If no observation is within 21 days of target-364d:
        prediction = last_obs (pure persistence fallback)
- If gap > 28 (long lag):
    M = target_end_date.month, W = ceil(target_end_date.day / 7)
    prediction = mean of all history rows matching (month == M and week_of_month == W)
    Fallback: overall mean of available history.
- If history is empty: prediction = 0.0
- Ensure prediction is finite and nonnegative.

Rationale:
In the short-lag case, recent rows may show a sharp seasonal ramp (e.g., 101->347).
Pure persistence would under-predict if the season continues to intensify.
The same-week-last-year value (using 364-day offset to preserve day-of-week)
provides a seasonal anchor. The 50/50 blend hedges between current level and
expected seasonal trajectory, reducing MAE when the season is in a consistent
phase but the current year's level differs from last year's.

Deviation from parent: The parent used pure persistence for gap <= 28 and
same-month-last-year mean for gap > 28. This implementation blends persistence
with a seasonal anchor for short lag, and uses multi-year month+week-of-month
averaging for long lag (more robust than single-year month average).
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
    last_obs = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short lag: seasonal-blend persistence
        # Find closest observation to (target_end_date - 364 days)
        seasonal_ref_date = target_end_date - pd.Timedelta(days=364)

        # Compute absolute date differences
        date_diffs = (df["date"] - seasonal_ref_date).abs()
        closest_idx = date_diffs.idxmin()
        closest_date = df["date"].iloc[closest_idx]
        closest_diff_days = abs((closest_date - seasonal_ref_date).days)

        if closest_diff_days <= 21:
            # Within 21-day window: use 50/50 blend
            swly = float(df["admissions"].iloc[closest_idx])
            prediction = 0.5 * last_obs + 0.5 * swly
        else:
            # No observation within 21 days: pure persistence
            prediction = last_obs
    else:
        # Long lag: multi-year month + week-of-month average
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