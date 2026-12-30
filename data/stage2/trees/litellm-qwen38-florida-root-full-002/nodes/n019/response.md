

```python
"""
Same-week-last-year for long lag (n008-d001).

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation's admissions value (persistence).
- If gap > 28: compute annual_date = target_end_date - 364 days.
  Find all history rows within +/-21 days of annual_date.
  If any exist, select the one closest to annual_date and use its admissions value.
  This captures the most recent year's seasonal level without dilution from older seasons.
  Fallback: if no row within +/-21 days, use month+week-of-month average (parent approach).
  If still no match, use overall mean of available history.
- If history is empty, output 0.0.
- Ensure prediction is finite and nonnegative.

Deviation from parent: The parent's month+week-of-month average mixes observations
from multiple years (e.g., both 2022 and 2023 November week-3), which can dilute the
signal when flu intensity differs between years. This implementation prioritizes the
single closest observation to the same-week-last-year date, which better reflects
current seasonal conditions.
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
        # Seasonal branch: same-week-last-year
        annual_date = target_end_date - pd.Timedelta(days=364)

        # Find all history rows within +/-21 days of annual_date
        candidates = df[
            (df["date"] >= annual_date - pd.Timedelta(days=21))
            & (df["date"] <= annual_date + pd.Timedelta(days=21))
        ]

        if len(candidates) > 0:
            # Pick the closest observation to the annual date
            closest_idx = (candidates["date"] - annual_date).abs().idxmin()
            prediction = float(df.loc[closest_idx, "admissions"])
        else:
            # Fallback: month + week-of-month average (parent approach)
            M = target_end_date.month
            W = week_of_month(target_end_date.day)

            df["month"] = df["date"].dt.month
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