

```python
"""
Persistence short-lag and bounded long-lag seasonal blend for weekly Texas
influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Use the last
  observation value directly (persistence). This avoids the added noise from
  trend extrapolation on very short horizons.
- Long-lag (target more than 28 days beyond last observation): Blend 50%
  prior-year target value with 50% ratio-adjusted prior-year target value.
  The ratio captures inter-annual level shifts by comparing the latest
  observation to its own prior-year equivalent. Blending with the raw prior
  target reduces single-week ratio variance.

Fallbacks:
- If prior_anchor_val is 0 or not found: use prior_target_val directly.
- If prior_target_val not found within 14 days: use median of last min(12, n)
  observations.
- If no observations at all: prediction = 0.

Deviation from parent:
- Replaced 6-week linear trend extrapolation with simple persistence for
  short-lag origins (trend added noise on 1-4 week horizons).
- Replaced pure ratio adjustment with 50/50 blend for long-lag origins to
  reduce variance from a single ratio estimate.
- Used 52 weeks (364 days) instead of 365 days for prior-year alignment to
  maintain weekly calendar consistency.

Control check (n017):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 → closest obs = 373
- prior_anchor = 2024-04-27 - 52w = 2023-04-29 → closest obs = 110
- ratio = 150/110 ≈ 1.3636; ratio_pred = 373 * 1.3636 ≈ 508.6
- prediction = 0.5*373 + 0.5*508.6 ≈ 440.8
"""

import json
import os

import numpy as np
import pandas as pd


def closest(df, d):
    """Find the nearest observation to date d within 14 calendar days.
    Tie-break: choose the earliest date. Returns admissions as float or None."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - d).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=14):
        return None
    candidates = df[diffs == min_diff]
    earliest_date = candidates["date"].min()
    return float(df.loc[df["date"] == earliest_date, "admissions"].iloc[0])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target = pd.Timestamp(task["target_end_date"])

    # Cutoff: only use observations published by issue_date (and before target)
    if "issue_date" in task:
        cutoff = min(pd.Timestamp(task["issue_date"]), target)
    else:
        cutoff = target

    # Read and prepare history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= cutoff
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        lag_days = (target - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence
            prediction = last_val
            if not np.isfinite(prediction) or prediction < 0:
                prediction = 0.0
        else:
            # Long-lag: bounded seasonal blend
            prior_target_date = target - pd.Timedelta(weeks=52)
            prior_anchor_date = last_date - pd.Timedelta(weeks=52)

            prior_target_val = closest(df, prior_target_date)
            prior_anchor_val = closest(df, prior_anchor_date)

            if prior_target_val is not None:
                if prior_anchor_val is not None and prior_anchor_val > 0:
                    ratio = last_val / prior_anchor_val
                    ratio_pred = prior_target_val * ratio
                    prediction = 0.5 * prior_target_val + 0.5 * ratio_pred
                else:
                    prediction = prior_target_val
            else:
                k = min(12, n)
                prediction = float(df["admissions"].iloc[-k:].median())

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```