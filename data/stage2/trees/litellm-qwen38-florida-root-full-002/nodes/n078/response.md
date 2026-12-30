

```python
"""
Short-lag seasonal-ratio persistence.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 28: use the last observation value v, then find prior-year anchors:
  - target_prev = target_end_date - 364 days
  - last_prev = last_date - 364 days
  - Find closest history row to target_prev within 7 days (tie-break: earlier date)
  - Find closest history row to last_prev within 7 days (tie-break: earlier date)
  - If both anchors exist and last_prev value x > 0 and finite:
    ratio = target_prev_value / x, clipped to [0.5, 2.0]
    prediction = v * ratio
  - Otherwise fall back to pure persistence v
- If gap > 28: keep parent's seasonal branch (month + week_of_month matching,
  fallback to closest to target-364 within ±14 days, then overall mean)

Deviation from parent: The short-lag branch is changed from pure persistence
to seasonal-ratio persistence. When the last observation is recent (gap <= 28),
we use the prior-year week-over-week ratio to adjust for seasonal acceleration
or deceleration, rather than assuming flat persistence. This should reduce
bias during accelerating or decelerating flu weeks when 52-week anchors are
available.
"""

import json
import math
import os
import pandas as pd


def week_of_month(day_of_month):
    """Compute week-of-month as ceil(day_of_month / 7)."""
    return math.ceil(day_of_month / 7)


def find_closest(df, target_date, max_days=7):
    """Find the row in df closest to target_date within max_days.
    Tie-break by earlier date. Returns the row (as a Series) or None."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask].copy()
    if candidates.empty:
        return None
    candidates["_diff"] = (candidates["date"] - target_date).abs()
    min_diff = candidates["_diff"].min()
    tied = candidates[candidates["_diff"] == min_diff]
    # df is sorted by date, so first row in tied is the earliest
    return tied.iloc[0]


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Fallback: if history is empty, output 0.0
    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Ensure sorted by date
    df = df.sort_values("date").reset_index(drop=True)

    # Compute gap between last observation and target end date
    last_obs_date = df["date"].iloc[-1]
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-lag seasonal-ratio persistence
        v = float(df["admissions"].iloc[-1])

        target_prev = target_end_date - pd.Timedelta(days=364)
        last_prev = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to target_prev within 7 days
        target_anchor = find_closest(df, target_prev, max_days=7)
        # Find closest row to last_prev within 7 days
        last_anchor = find_closest(df, last_prev, max_days=7)

        if target_anchor is not None and last_anchor is not None:
            x = float(last_anchor["admissions"])
            target_prev_value = float(target_anchor["admissions"])

            if math.isfinite(x) and x > 0 and math.isfinite(target_prev_value):
                ratio = target_prev_value / x
                ratio = max(0.5, min(2.0, ratio))
                prediction = v * ratio
            else:
                prediction = v
        else:
            prediction = v
    else:
        # Seasonal branch: same-period-last-year signal (parent's logic)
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