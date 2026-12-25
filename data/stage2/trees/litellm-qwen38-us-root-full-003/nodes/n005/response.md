

```python
"""
Recency-weighted multi-year seasonal average for weekly US influenza hospital admissions.

Mechanism: Instead of using a single year's analogue (as the parent does), this method
finds the observation closest to the same ISO week across up to 3 prior years and
computes a weighted average with exponential recency decay (0.7 per year). The most
recent year gets weight 1.0, the next gets 0.7, and the oldest gets 0.49.

This reduces variance from atypical seasons while still favoring the most recent year.
Expected improvement on long-lag origins where the target week falls in a different
seasonal phase than the last observation, and where the single-year analogue may be
unrepresentative.

Fallback: If no year's value is found within 21 days of the anchor, use persistence
(last observed value).

Deviation from plan: The plan specifies range(ty-1, ty-4, -1) which yields [ty-1, ty-2,
ty-3]. Implemented exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Determine target ISO week and year
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])  # ISO week number
    ty = int(target_iso[0])  # ISO year

    # For each prior year, find the closest observation to the same ISO week
    years_found = []  # list of (year, value) tuples, most recent first

    for Y in range(ty - 1, ty - 4, -1):
        # Compute the Saturday of ISO week tw in ISO year Y
        # Jan 4 is always in ISO week 1 of its year
        jan4 = pd.Timestamp(year=Y, month=1, day=4)
        monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
        saturday_target_week = monday_week1 + pd.Timedelta(weeks=tw - 1, days=5)

        # Find closest observation in history
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()

        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    # Fallback: persistence if no years found
    if not years_found:
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Compute recency weights: most recent year gets 1.0, next 0.7, next 0.49
        values = np.array([v for _, v in years_found], dtype=np.float64)
        weights = np.array([0.7 ** i for i in range(len(years_found))], dtype=np.float64)

        # Weighted average
        forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = float(df["admissions"].iloc[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```