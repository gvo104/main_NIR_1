

```python
#!/usr/bin/env python3
"""
Pure 52-week-aligned seasonal ratio for weekly Texas influenza hospital
admissions forecasting.

Mechanism:
- For ALL origins (regardless of gap between last observation and target),
  compute:
  1. target_anchor: find_best_seasonal_anchor(df, target_end_date) — tries
     offsets 364/365/366 days before target_end_date, selecting the closest
     observation within 14 days (tie-break to 364), expanding to 28 days if
     needed, fallback to median.
  2. recent_anchor: find_best_seasonal_anchor(df, last_date) — same logic
     but relative to the last observation date.
  3. ratio = latest_admission / recent_anchor, clipped [0.1, 5.0];
     if recent_anchor <= 0, ratio = 1.0.
  4. prediction = max(0, target_anchor * ratio).

- Fallback: if df has < 2 rows, use the single available value.

Rationale (direction n045-d000):
The seasonal ratio mechanism (n003, MAE 360.65) outperforms the hybrid
persistence+ratio approach (n021/n045, MAE 658.01). The persistence branch
for short-lag origins (gap <= 30 days) assumed near-flatness over 2 weeks,
which fails during flu season ramp-up. Removing the gap-based branch and
applying the 52-week-aligned ratio universally should restore performance
to ~360 MAE, since the ratio captures seasonal shape that persistence
discards even at 14-day lags.

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admission(df, ref_date, max_days=14):
    """Find the admission value of the row closest to ref_date within max_days.
    Returns (value, distance) or (None, None) if no row falls within the window."""
    mask = (df["date"] >= ref_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=max_days)
    )
    subset = df[mask]
    if subset.empty:
        return None, None
    distances = (subset["date"] - ref_date).abs()
    idx = distances.idxmin()
    return float(df.loc[idx, "admissions"]), int(distances.min().days)


def find_best_seasonal_anchor(df, ref_date_base):
    """Try offsets 364, 365, 366 from ref_date_base. For each, find nearest
    observation within 14 days. Select the one with smallest date distance,
    tie-breaking to offset 364. If none within 14 days, expand to 28.
    If still none, return overall median."""
    offsets = [364, 365, 366]

    # Try 14-day window first
    best_value = None
    best_distance = None
    best_offset = None

    for offset in offsets:
        ref_date = ref_date_base - pd.Timedelta(days=offset)
        value, dist = find_nearest_admission(df, ref_date, max_days=14)
        if value is not None:
            if (
                best_distance is None
                or dist < best_distance
                or (dist == best_distance and offset < best_offset)
            ):
                best_value = value
                best_distance = dist
                best_offset = offset

    if best_value is not None:
        return best_value

    # Expand to 28-day window
    best_value = None
    best_distance = None
    best_offset = None

    for offset in offsets:
        ref_date = ref_date_base - pd.Timedelta(days=offset)
        value, dist = find_nearest_admission(df, ref_date, max_days=28)
        if value is not None:
            if (
                best_distance is None
                or dist < best_distance
                or (dist == best_distance and offset < best_offset)
            ):
                best_value = value
                best_distance = dist
                best_offset = offset

    if best_value is not None:
        return best_value

    # Fallback: overall median
    return float(df["admissions"].median())


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    elif len(df) == 1:
        # Fallback: single observation
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Pure seasonal ratio for ALL origins (no gap-based branching)
        target_anchor = find_best_seasonal_anchor(df, target_end_date)
        recent_anchor = find_best_seasonal_anchor(df, last_date)

        # Compute ratio
        if recent_anchor > 0:
            ratio = latest_admission / recent_anchor
            ratio = float(np.clip(ratio, 0.1, 5.0))
        else:
            ratio = 1.0

        prediction = max(0.0, target_anchor * ratio)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```