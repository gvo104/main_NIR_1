

```python
#!/usr/bin/env python3
"""
Seasonal-ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- For ALL origins (both gap_days <= 30 and gap_days > 30), use the same
  seasonal-ratio routine:
    target_anchor = nearest observation to (target_end_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    recent_anchor = nearest observation to (last_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0]
      (if recent_anchor <= 0, ratio = 1.0)
    prediction = max(0, target_anchor * ratio)

Deviations from parent:
The parent used weighted persistence (0.5*last + 0.3*second_last + 0.2*third_last)
for gap_days <= 30. Per direction n021-d000, this is replaced with the same
seasonal-ratio routine used in the long branch. The rationale is that prior-year
seasonal shape combined with current level should outperform simple persistence
for the 28 14-day-lag origins, leveraging seasonal phase information.

Fallbacks:
- Empty history -> 0
- One row -> that row's value
- Missing anchors after expansion -> overall median
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admission(df, ref_date, max_days=14):
    """Find the admission value of the row closest to ref_date within max_days.
    Returns None if no row falls within the window."""
    mask = (df["date"] >= ref_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=max_days)
    )
    subset = df[mask]
    if subset.empty:
        return None
    distances = (subset["date"] - ref_date).abs()
    idx = distances.idxmin()
    return float(df.loc[idx, "admissions"])


def seasonal_ratio_forecast(df, target_end_date, last_date, latest_admission):
    """Compute seasonal-ratio forecast using prior-year anchors."""
    # Find target_anchor: nearest to target_end_date - 365
    target_ref = target_end_date - pd.Timedelta(days=365)
    target_anchor = find_nearest_admission(df, target_ref, max_days=14)
    if target_anchor is None:
        target_anchor = find_nearest_admission(df, target_ref, max_days=28)
    if target_anchor is None:
        target_anchor = float(df["admissions"].median())

    # Find recent_anchor: nearest to last_date - 365
    recent_ref = last_date - pd.Timedelta(days=365)
    recent_anchor = find_nearest_admission(df, recent_ref, max_days=14)
    if recent_anchor is None:
        recent_anchor = find_nearest_admission(df, recent_ref, max_days=28)
    if recent_anchor is None:
        recent_anchor = float(df["admissions"].median())

    # Compute ratio
    if recent_anchor > 0:
        ratio = latest_admission / recent_anchor
        ratio = float(np.clip(ratio, 0.1, 5.0))
    else:
        ratio = 1.0

    return max(0.0, target_anchor * ratio)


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
        # Fallback: single observation regardless of gap
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Both short-lag and long-lag use the same seasonal-ratio routine
        prediction = seasonal_ratio_forecast(
            df, target_end_date, last_date, latest_admission
        )

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```