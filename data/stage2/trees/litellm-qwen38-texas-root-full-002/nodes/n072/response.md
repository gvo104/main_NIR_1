

```python
"""
Damped seasonal ratio for long-lag origins.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days
- Short-lag (lag_days <= 28): use parent's mechanism unchanged:
  prior_target_val * last_val / prior_anchor_val
- Long-lag (lag_days > 28): damp the ratio toward 1.0 to reduce
  overcorrection when an April-to-April level shift is applied to a
  fall/winter target:
    ratio = last_val / prior_anchor_val
    damped_ratio = 0.5 * 1.0 + 0.5 * ratio
    prediction = prior_target_val * damped_ratio

- prior_target_val: closest observation to (target_end_date - 52 weeks)
- prior_anchor_val: closest observation to (last_observed_date - 52 weeks)
- last_val: the most recent observed admissions value

The 'closest' function finds the nearest history date within 14 calendar days
of a given date (ties broken by earliest date).

Fallbacks:
- If prior_anchor_val is None or <= 0: use prior_target_val directly
  (equivalent to ratio=1.0, damped_ratio=1.0).
- If prior_target_val is None: use median of last min(12, n) observations.
- If n == 0: prediction = 0.

Control check (long_lag):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2023-11-18 -> 373
- prior_anchor = 2023-04-29 -> 110
- ratio = 150/110 = 1.3636
- damped_ratio = 0.5 + 0.5*1.3636 = 1.1818
- prediction = 373 * 1.1818 = 440.8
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
        lag_days = (target - last_date).days

        prior_target_val = find_closest(df, target - pd.Timedelta(weeks=52))
        prior_anchor_val = find_closest(df, last_date - pd.Timedelta(weeks=52))

        if prior_target_val is not None:
            if lag_days <= 28:
                # Short-lag: parent's mechanism unchanged
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    prediction = prior_target_val * last_val / prior_anchor_val
                else:
                    prediction = prior_target_val
            else:
                # Long-lag: damped ratio toward 1.0
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    ratio = last_val / prior_anchor_val
                    damped_ratio = 0.5 * 1.0 + 0.5 * ratio
                    prediction = prior_target_val * damped_ratio
                else:
                    # Fallback: no valid anchor, use prior_target_val directly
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