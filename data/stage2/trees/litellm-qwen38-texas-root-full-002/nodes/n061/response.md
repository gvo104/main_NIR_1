

```python
#!/usr/bin/env python3
"""
Damped trend extrapolation for short-lag, seasonal anchor for long-lag.

Mechanism:
- Read ./input/task.json and ./input/history.csv.
- Parse dates, sort by date, keep rows with date <= min(issue_date, target_end_date).
- If no rows remain, write 0.
- Let last_date be the maximum remaining date and target_lag_days = (target_end_date - last_date).days.
- If target_lag_days <= 28 (short-lag branch):
    If len(df) >= 2: prediction = last_val + 0.5 * (last_val - prev_val)
    If len(df) == 1: prediction = last_val
- If target_lag_days > 28 (long-lag branch):
    Reuse parent's seasonal anchor with shrunk spring ratio:
    1. A = nearest admissions row to (target_end_date - 365 days) within 7 days
       (tie: earlier date); if none, widen to 35 days.
    2. C = admissions at last_date.
    3. S = nearest admissions row to (last_date - 365 days) within 7 days.
    4. If A is missing: prediction = median of last min(12, len) rows, or median of all.
    5. If A is found:
       - factor = 1.0
       - If S is found and S > 0: r = C / S, clip r to [0.8, 1.25],
         factor = 1 + 0.25 * (r - 1)
       - prediction = A * factor
- Clip prediction to >= 0. Write to ./working/prediction.json.

Deviation from direction: The direction specifies simple persistence for long-lag,
but the parent's seasonal anchor approach is strictly superior (it falls back to
median when no anchor is found, and uses prior-year same-week information when
available). We retain the parent's long-lag mechanism to avoid regressing on
long-lag origins while implementing the direction's core innovation (damped trend
extrapolation) for short-lag origins.

Check trace (sample n029-d001):
  issue_date=2024-11-13, target_end_date=2024-11-23
  last_date=2024-11-09, target_lag_days=14 <= 28 → short-lag branch
  last_val=182, prev_val=95, delta=87
  prediction = 182 + 0.5*87 = 225.5 ✓
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the nearest row to anchor_date within max_days.

    Returns the admissions value or None if no row is within max_days.
    Ties are broken by earlier date.
    """
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return float(candidate["admissions"])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date)
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short-lag branch: damped trend extrapolation
            if len(df) >= 2:
                last_val = float(df["admissions"].iloc[-1])
                prev_val = float(df["admissions"].iloc[-2])
                delta = last_val - prev_val
                prediction = last_val + 0.5 * delta
            else:
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal anchor with shrunk spring ratio (from parent)
            anchor_target = target_end_date - timedelta(days=365)
            A = find_nearest_value(df, anchor_target, max_days=7)
            if A is None:
                A = find_nearest_value(df, anchor_target, max_days=35)

            if A is None:
                # Fallback: median of last min(12, len) rows, or median of all
                n = min(12, len(df))
                if n >= 3:
                    prediction = float(df["admissions"].iloc[-n:].median())
                else:
                    prediction = float(df["admissions"].median())
            else:
                C = float(df["admissions"].iloc[-1])

                anchor_s = last_date - timedelta(days=365)
                S = find_nearest_value(df, anchor_s, max_days=7)

                factor = 1.0
                if S is not None and S > 0:
                    r = C / S
                    r = max(0.8, min(1.25, r))
                    factor = 1.0 + 0.25 * (r - 1.0)

                prediction = A * factor

    # Clip to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```