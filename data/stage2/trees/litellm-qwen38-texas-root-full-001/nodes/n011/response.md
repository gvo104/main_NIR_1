

```python
"""
Lag-gated prior-year target anchor for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, use a prior-year seasonal anchor: find the observation
  nearest to (target_end_date - 1 year) in the kept history, and use its value.
  Search radius expands from 7 to 14 to 21 days; ties broken by later date.
- Fallback chain: 1-year anchor → 2-year anchor → median of rows within 7 days
  of the 1-year anchor → last valid observation → 0.

Rationale:
During long-lag origins (161-203 days), the latest observation is from spring
(stale) while the target is in autumn/winter. The prior-year value at the same
calendar week captures the seasonal level much better than persistence.
For short-lag origins (<= 21 days), persistence remains appropriate as the
latest observation is recent and relevant.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, anchor_date, max_days):
    """Find the row in df nearest to anchor_date within max_days.
    Ties broken by later date. Returns (date, value) or (None, None)."""
    if len(df) == 0:
        return None, None

    diffs = (df["date"] - anchor_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask]

    if len(candidates) == 0:
        return None, None

    min_diff = (candidates["date"] - anchor_date).abs().min()
    tied = candidates[(candidates["date"] - anchor_date).abs() == min_diff]

    # Tie: pick later date
    best = tied.sort_values("date", ascending=False).iloc[0]
    return best["date"], best["admissions"]


def _anchor_step(df, target_end_date):
    """Try 1-year anchor, then 2-year, then median near 1-year, then last valid obs, then 0."""
    # 1-year shift with expanding radius
    anchor_1yr = target_end_date - pd.DateOffset(years=1)
    d, v = find_nearest_row(df, anchor_1yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_1yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # 2-year shift with expanding radius
    anchor_2yr = target_end_date - pd.DateOffset(years=2)
    d, v = find_nearest_row(df, anchor_2yr, 7)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 14)
    if d is None:
        d, v = find_nearest_row(df, anchor_2yr, 21)

    if d is not None and pd.notna(v):
        return max(0.0, float(v))

    # Median of kept rows within 7 days of the one-year target anchor
    diffs = (df["date"] - anchor_1yr).abs()
    mask = diffs <= pd.Timedelta(days=7)
    candidates = df[mask]
    if len(candidates) > 0:
        vals = candidates["admissions"].dropna()
        if len(vals) > 0:
            return max(0.0, float(vals.median()))

    # Last valid observation
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            return max(0.0, float(val))

    return 0.0


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        # No valid observation, go directly to anchor step
        prediction = _anchor_step(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            prediction = _anchor_step(df, target_end_date)

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```