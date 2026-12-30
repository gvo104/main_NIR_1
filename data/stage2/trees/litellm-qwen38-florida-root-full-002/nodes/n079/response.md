

```python
"""
Long-lag 52-week nearest analogue forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use pure persistence — the last observation is the prediction.
- If gap > 28: use a date-matched 52-week analogue as the primary seasonal anchor.
  Set annual_date = target_end_date - 364 days. Select history rows with dates
  within 14 days of annual_date and choose the row with minimum absolute date
  difference, breaking ties by earlier date. If found, prediction is that row's
  admissions. If no row is within 14 days, fall back to the same month/week-of-month
  mean; if that is empty, use the overall mean of released history; if history is
  empty, write 0.0.

Deviation from parent: The long-gap branch (gap > 28) is reordered. The parent
first averaged same month/week-of-month rows, which can be phase-misaligned.
This version prioritizes the precise 52-week calendar alignment, which preserves
season phase and uses the most recent prior season's value at the same calendar
position. The month/wom mean is now only a fallback when no row exists within
±14 days of the 52-week analogue date.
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
        # Pure persistence: use the last observation as the forecast
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-gap branch: 52-week nearest analogue
        annual_date = target_end_date - pd.Timedelta(days=364)

        # Find rows within ±14 days of annual_date
        candidates = df[
            (df["date"] >= annual_date - pd.Timedelta(days=14))
            & (df["date"] <= annual_date + pd.Timedelta(days=14))
        ]

        if len(candidates) > 0:
            # Pick the closest observation to the annual date
            # Breaking ties by earlier date
            candidates = candidates.copy()
            candidates["dist"] = (candidates["date"] - annual_date).abs()
            candidates = candidates.sort_values(["dist", "date"])
            prediction = float(candidates["admissions"].iloc[0])
        else:
            # Fallback: same month + week-of-month mean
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