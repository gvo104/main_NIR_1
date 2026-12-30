

```python
#!/usr/bin/env python3
"""
Long-lag recent-season mean ratio forecast for weekly Texas influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- If gap_days > 90 (long-lag branch):
    target_anchor = nearest observation to (target_end_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    recent_anchor = nearest observation to (last_date - 365 days),
      expanding search window from ±14 to ±28 days, else overall median.
    current_level = mean of the last min(6, len(df)) admissions.
    ratio = clip(current_level / recent_anchor, 0.1, 5.0)
      (if recent_anchor <= 0, ratio = 1.0)
    prediction = max(0, target_anchor * ratio)
- Otherwise (short-lag branch, gap_days <= 90):
    Same as parent: ratio = clip(latest / recent_anchor, 0.1, 5.0)
    prediction = max(0, target_anchor * ratio)

Rationale:
For long-lag origins (gap > 90), the latest single week may be on a declining
trend away from the seasonal peak. Using the mean of the last six released
weeks provides a more stable representation of the current season's level,
yielding a more reliable ratio to the prior-year same-phase anchor.

Deviations from parent:
The parent used only the latest single observation for the ratio in all cases.
Per direction n044-d001, for gap > 90 we replace `latest_admission` with
`current_level` (mean of last 6 weeks) to better capture the current-season
level when the most recent observation is on a declining trajectory.

Fallbacks:
- Empty history -> 0
- One row -> that row's value
- Missing anchors after expansion -> overall median
- recent_anchor <= 0 -> ratio = 1.0
- Non-finite values -> 0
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


def find_anchor(df, ref_date):
    """Find anchor with expanding window: ±14, then ±28, else median."""
    anchor = find_nearest_admission(df, ref_date, max_days=14)
    if anchor is None:
        anchor = find_nearest_admission(df, ref_date, max_days=28)
    if anchor is None:
        anchor = float(df["admissions"].median())
    return anchor


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= issue_date and <= target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] <= target_end_date)].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    elif len(df) == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        # Find target_anchor: nearest to target_end_date - 365
        target_ref = target_end_date - pd.Timedelta(days=365)
        target_anchor = find_anchor(df, target_ref)

        # Find recent_anchor: nearest to last_date - 365
        recent_ref = last_date - pd.Timedelta(days=365)
        recent_anchor = find_anchor(df, recent_ref)

        if gap_days > 90:
            # Long-lag branch: use mean of last min(6, len(df)) rows
            n_recent = min(6, len(df))
            current_level = float(df["admissions"].iloc[-n_recent:].mean())
        else:
            # Short-lag branch: use latest observation
            current_level = latest_admission

        # Compute ratio
        if recent_anchor > 0:
            ratio = current_level / recent_anchor
            ratio = float(np.clip(ratio, 0.1, 5.0))
        else:
            ratio = 1.0

        prediction = max(0.0, target_anchor * ratio)

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```