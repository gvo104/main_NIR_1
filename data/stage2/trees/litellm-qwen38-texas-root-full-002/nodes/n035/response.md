

```python
"""
52-week seasonal-ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Both short-lag (target within 28 days of last observation) and long-lag
  (target more than 28 days beyond last observation) use the same ratio
  adjustment: prior_target_val * last_val / prior_anchor_val.
  This captures inter-annual level shifts uniformly across all horizons.

- prior_target_val: closest observation to (target_end_date - 52 weeks)
- prior_anchor_val: closest observation to (last_observed_date - 52 weeks)
- last_val: the most recent observed admissions value

The 'closest' function finds the nearest history date within 14 calendar days
of a given date (ties broken by earliest date).

Fallbacks:
- If prior_anchor_val is None or <= 0: use prior_target_val directly.
- If prior_target_val is None: use median of last min(12, n) observations.
- If n == 0: prediction = 0.

Control check (n016-d001):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 -> closest obs 2023-11-18 -> 373
- prior_anchor = 2024-04-27 - 52w = 2023-04-30 -> closest obs 2023-04-29 -> 110
- prediction = 373 * 150 / 110 ≈ 508.6
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest(df, target_date, max_days=14):
    """Find the closest observation to target_date within max_days.
    Ties broken by earliest date. Returns admissions value (float) or None."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff.days > max_days:
        return None
    # Among all rows within max_days, find the closest to target_date
    # Tie: choose earliest date
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]
    if len(candidates) == 0:
        return None
    diffs = (candidates["date"] - target_date).abs()
    min_diff_val = diffs.min()
    tied = candidates[diffs == min_diff_val]
    if len(tied) > 1:
        tied = tied.sort_values("date")
    return float(tied["admissions"].iloc[0])


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df[df["date"] <= cutoff].sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        # Unified ratio mechanism for all lags
        prior_target_val = find_closest(df, target - pd.Timedelta(weeks=52))
        prior_anchor_val = find_closest(df, last_date - pd.Timedelta(weeks=52))

        if prior_target_val is not None:
            if prior_anchor_val is not None and prior_anchor_val > 0:
                prediction = prior_target_val * last_val / prior_anchor_val
            else:
                prediction = prior_target_val
        else:
            k = min(12, n)
            prediction = float(df["admissions"].iloc[-k:].median())

    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```