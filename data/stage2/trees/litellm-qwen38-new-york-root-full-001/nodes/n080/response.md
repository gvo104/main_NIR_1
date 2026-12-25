

```python
#!/usr/bin/env python3
"""
Seasonal ratio projection for fresh origins with seasonal anchor fallback for stale origins.

Mechanism:
- When the latest observation is within 28 days of target_end_date (fresh data),
  compute a year-over-year seasonal ratio: find the value from last year at the
  same time as the latest observation (prev_anchor = latest_date - 364 days) and
  the value from last year at the same time as the target week
  (target_anchor = target_end_date - 364 days). The ratio
  (y_target_prev / y_prev) captures the expected seasonal acceleration (e.g., flu
  onset ramp-up) and is applied to the latest observation.
- When the latest observation is more than 28 days stale, fall back to a
  same-week-last-year seasonal anchor (target_end_date - 364 days), using the
  closest available row within 28 days of the anchor.

This approach outperforms EWMA on fresh origins during flu onset because it
directly captures the seasonal growth pattern rather than blending in pre-season
low values that drag the EWMA down.

Steps:
1. Read task.json for target_end_date; read and sort history.csv by date.
2. If n==0, prediction=0.
3. Compute lag_days=(target_end_date - latest_date).days, clamped to >=0.
4. If lag_days > 28: use seasonal anchor (target_end_date - 364 days, closest
   row within 28 days), else latest value.
5. If lag_days <= 28 (fresh origin):
   a. prev_anchor = latest_date - 364 days. Find closest row within 14 days -> y_prev.
   b. target_anchor = target_end_date - 364 days. Find closest row within 14 days -> y_target_prev.
   c. If y_prev > 0 and both lookups succeeded: prediction = latest_value * (y_target_prev / y_prev).
   d. Fallback: prediction = latest_value (persistence).
6. Clamp to finite nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, anchor_date, max_days=14):
    """Find the row in df closest to anchor_date within max_days.
    Returns the admissions value or None if no row within max_days."""
    diffs = (df["date"] - anchor_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Filter out nonfinite admissions
        df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

        if len(df) == 0:
            prediction = 0.0
        else:
            n = len(df)
            latest_date = df["date"].iloc[-1]
            latest_val = float(df["admissions"].iloc[-1])

            # Compute lag in days
            lag_days = (target_end_date - latest_date).days
            if lag_days < 0:
                lag_days = 0

            if lag_days <= 28:
                # Fresh origin: seasonal ratio projection
                prev_anchor = latest_date - pd.Timedelta(days=364)
                target_anchor = target_end_date - pd.Timedelta(days=364)

                y_prev = find_closest(df, prev_anchor, max_days=14)
                y_target_prev = find_closest(df, target_anchor, max_days=14)

                if y_prev is not None and y_target_prev is not None and y_prev > 0:
                    prediction = latest_val * (y_target_prev / y_prev)
                else:
                    # Fallback: persistence
                    prediction = latest_val
            else:
                # Stale origin: seasonal anchor
                anchor_date = target_end_date - pd.Timedelta(days=364)
                y_anchor = find_closest(df, anchor_date, max_days=28)

                if y_anchor is not None:
                    prediction = y_anchor
                else:
                    prediction = latest_val

    # Clamp to finite nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```