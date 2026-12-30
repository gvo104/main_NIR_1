

```python
"""
Upward momentum adjustment for short-lag origins with prior-year blend for long-lag.

Mechanism:
- Read task.json and history.csv.
- Identify d0/v0 (last valid observation) and d1/v1 (second-to-last valid observation).
- Compute lag = (target_end_date - d0).days.
- If lag <= 21 and v1 is not None and v1 > 0:
    - Compute change = v0 - v1.
    - If change / v1 > 0.3 (strong positive week-over-week change),
      set prediction = v0 + 0.25 * change (momentum adjustment).
    - Otherwise, set prediction = v0 (simple persistence).
- If lag > 21:
    - Use the parent's 50/50 blend of v0 and the prior-year seasonal anchor
      (nearest observation to target_end_date - 1 year, expanding search radius
      7, 14, 21 days; ties broken by later date).
    - If no anchor found, fall back to persistence (v0).
- If fewer than 2 valid observations, prediction = v0 or 0.
- If v0 is None, predict 0.
- Clamp to max(0, prediction).

Rationale:
The parent (MAE 518.81) uses pure persistence for short-lag origins and a 50/50
blend with prior-year anchor for long-lag origins. This direction adds a targeted
momentum adjustment for short-lag origins where the most recent week shows strong
positive acceleration (>30% WoW), capturing seasonal onset dynamics. The long-lag
logic is preserved from the parent since it was a net improvement.

Control trace:
- d0=2024-11-09, v0=182; d1=2024-11-02, v1=95
- lag = (2024-11-23 - 2024-11-09).days = 14 <= 21
- change = 182 - 95 = 87; ratio = 87/95 = 0.916 > 0.3
- prediction = 182 + 0.25*87 = 203.75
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

    # Find d1/v1: second-to-last non-missing row
    d1 = None
    v1 = None
    if d0 is not None:
        for i in range(len(df) - 1, -1, -1):
            val = df["admissions"].iloc[i]
            if pd.notna(val) and df["date"].iloc[i] != d0:
                d1 = df["date"].iloc[i]
                v1 = float(val)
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
            # Short lag: apply momentum adjustment if conditions met
            if v1 is not None and v1 > 0:
                change = v0 - v1
                if change / v1 > 0.3:
                    prediction = v0 + 0.25 * change
                else:
                    prediction = v0
            else:
                prediction = v0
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