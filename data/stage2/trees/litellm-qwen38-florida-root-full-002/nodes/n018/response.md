

```python
"""
Lag-aware hybrid with exponentially weighted recent average for short gap.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use an exponentially weighted average of the last min(3, n)
  observations. Weights [1, 2, 4] are assigned from oldest to newest among
  the selected observations, so the most recent value gets the highest weight
  while still smoothing single-week spikes.
  - n >= 3: prediction = (v1*1 + v2*2 + v3*4) / 7
  - n == 2: prediction = (v1*1 + v2*2) / 3
  - n == 1: prediction = v1
  - n == 0: prediction = 0.0
- If gap > 28: the series is in a different seasonal phase, so a
  same-period-last-year signal is needed. Find all history rows matching
  (month == target_month) AND (week_of_month == target_wom) where
  week_of_month = ceil(day_of_month / 7). Prediction = mean of matches.
  If no matches, find the observation closest to (target_end_date - 364 days)
  within ±14 days and use its value. If still no match, use overall mean.

Deviation from parent: The short-lag branch (gap <= 28) is changed from pure
persistence to an exponentially weighted average of the last up to 3
observations, reducing over-reaction to single-week spikes.

Fallback: if history is empty, output 0.0. Ensure prediction is finite and
nonnegative.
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
        # Exponentially weighted average of last min(3, n) observations
        n = len(df)
        if n == 0:
            prediction = 0.0
        elif n == 1:
            prediction = float(df["admissions"].iloc[-1])
        elif n == 2:
            v1 = float(df["admissions"].iloc[-2])
            v2 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2) / 3.0
        else:
            v1 = float(df["admissions"].iloc[-3])
            v2 = float(df["admissions"].iloc[-2])
            v3 = float(df["admissions"].iloc[-1])
            prediction = (v1 * 1 + v2 * 2 + v3 * 4) / 7.0
    else:
        # Seasonal branch: same-period-last-year signal
        M = target_end_date.month
        W = week_of_month(target_end_date.day)

        # Add month and week-of-month columns to history
        df["month"] = df["date"].dt.month
        df["dom"] = df["date"].dt.day
        df["wom"] = df["dom"].apply(week_of_month)

        # Find all rows matching target month and week-of-month
        matches = df[(df["month"] == M) & (df["wom"] == W)]

        if len(matches) > 0:
            prediction = float(matches["admissions"].mean())
        else:
            # Fallback: find observation closest to (target_end_date - 364 days)
            # within ±14 days
            annual_date = target_end_date - pd.Timedelta(days=364)
            candidates = df[
                (df["date"] >= annual_date - pd.Timedelta(days=14))
                & (df["date"] <= annual_date + pd.Timedelta(days=14))
            ]
            if len(candidates) > 0:
                # Pick the closest observation to the annual date
                closest_idx = (candidates["date"] - annual_date).abs().idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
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