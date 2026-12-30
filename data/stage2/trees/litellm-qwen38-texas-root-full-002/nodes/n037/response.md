

```python
"""
Raw prior-year seasonal forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Short-lag (target within 28 days of last observation): Use the last
  observation value directly (persistence).
- Long-lag (target more than 28 days beyond last observation): Use the raw
  prior-year target value (observation closest to target_end_date - 52 weeks,
  within 14 calendar days). No ratio adjustment is applied.

Rationale:
The parent used a 50/50 blend of the raw prior-year value and a ratio-adjusted
version. The ratio (last_val / prior_anchor_val) introduces variance from a
single-pair estimate. When the true inter-annual ratio is near 1, the raw
prior-year value alone has lower absolute error. Removing the ratio while
retaining the seasonal anchor should reduce MAE compared to the parent.

Fallbacks:
- If prior-year target observation not found within 14 days: use median of
  last min(12, n) observations.
- If no observations at all: prediction = 0.
- If prediction is not finite or negative: clamp to 0.

Control check (n017):
- last_date=2024-04-27, last_val=150, target_end_date=2024-11-16, lag=203d
- prior_target = 2024-11-16 - 52w = 2023-11-18 → closest obs = 373
- prediction = 373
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
        else:
            # Long-lag: raw prior-year seasonal value
            prior_target_date = target - pd.Timedelta(weeks=52)
            prior_target_val = closest(df, prior_target_date)

            if prior_target_val is not None:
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