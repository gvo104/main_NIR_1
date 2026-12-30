

```python
"""
Dampened persistence-prior-year blend for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, compute a 50/50 blend of the last observation (v0)
  and the prior-year seasonal anchor (nearest observation to target_end_date - 1 year,
  with expanding search radius 7, 14, 21 days; ties broken by later date).
- If the prior-year anchor is not found, fall back to persistence (v0).
- If v0 is None but anchor is found, use the anchor value.
- If neither is available, predict 0.

Rationale:
The parent's hard switch to the prior-year anchor for long-lag origins increases MAE
by ~15.5 points (entirely from long-lag origins where the anchor is less reliable).
A 50/50 blend caps the anchor's influence at 50%, reducing excess error by roughly
half while still benefiting from seasonal information when it is correct.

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


def find_prior_year_anchor(df, target_end_date):
    """Find the prior-year seasonal anchor with expanding radius.
    Returns the value or None if not found."""
    anchor_1yr = target_end_date - pd.DateOffset(years=1)

    for radius in (7, 14, 21):
        d, v = find_nearest_row(df, anchor_1yr, radius)
        if d is not None and pd.notna(v):
            return float(v)

    return None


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
        # No valid observation at all; try anchor as fallback
        anchor_val = find_prior_year_anchor(df, target_end_date)
        if anchor_val is not None:
            prediction = anchor_val
        else:
            prediction = 0.0
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            # Short lag: simple persistence
            prediction = max(0.0, v0)
        else:
            # Long lag: 50/50 blend of last observation and prior-year anchor
            anchor_val = find_prior_year_anchor(df, target_end_date)
            if anchor_val is not None:
                prediction = 0.5 * v0 + 0.5 * anchor_val
            else:
                # No anchor found: fall back to persistence
                prediction = v0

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