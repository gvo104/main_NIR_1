

```python
#!/usr/bin/env python3
"""
Seasonal ratio with 3-week weighted numerator for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Always use the 52-week-aligned seasonal ratio approach.
- target_anchor: find best seasonal match (offsets 364/365/366, nearest within
  14d, expand to 28d, fallback median) relative to target_end_date.
- recent_anchor: same procedure relative to the last observation date.
- Numerator: weighted_3 = 0.5*last + 0.3*second_last + 0.2*third_last
  (adjusted: 2 rows use 0.6/0.4, 1 row uses single value).
- ratio = weighted_3 / recent_anchor, clipped to [0.1, 5.0].
  If recent_anchor <= 0, ratio = 1.0.
- prediction = max(0, target_anchor * ratio).
- Fallback: if df empty, prediction = 0.

Deviation from parent:
The parent used a short-lag/long-lag split (weighted persistence for gap <= 30,
seasonal ratio with single-point numerator for gap > 30). This implementation
removes the split and always uses the seasonal ratio, with the key change being
the weighted 3-week numerator instead of the single latest observation. This
stabilizes the ratio against weekly reporting noise while preserving recent
momentum, reducing MAE on origins where the latest week is an outlier relative
to the trend.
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


def compute_weighted_numerator(df):
    """Compute weighted 3-week numerator with adjustments for fewer rows."""
    n = len(df)
    if n >= 3:
        last = float(df["admissions"].iloc[-1])
        second_last = float(df["admissions"].iloc[-2])
        third_last = float(df["admissions"].iloc[-3])
        return 0.5 * last + 0.3 * second_last + 0.2 * third_last
    elif n == 2:
        last = float(df["admissions"].iloc[-1])
        second_last = float(df["admissions"].iloc[-2])
        return 0.6 * last + 0.4 * second_last
    else:
        return float(df["admissions"].iloc[0])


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
    else:
        # Compute weighted 3-week numerator
        weighted_3 = compute_weighted_numerator(df)

        # Find target_anchor: best seasonal match relative to target_end_date
        target_anchor = find_best_seasonal_anchor(df, target_end_date)

        # Find recent_anchor: best seasonal match relative to last observation date
        last_date = df["date"].iloc[-1]
        recent_anchor = find_best_seasonal_anchor(df, last_date)

        # Compute ratio with weighted numerator
        if recent_anchor > 0:
            ratio = weighted_3 / recent_anchor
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