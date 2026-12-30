

```python
#!/usr/bin/env python3
"""
Additive seasonal with momentum for short lags - weekly Texas influenza hospital admissions.

Mechanism:
- Core forecast is additive seasonal: latest_observation + (target_anchor_value - recent_anchor_value).
  This directly anchors on the current level and adjusts by the seasonal difference between
  the target week's prior-year value and the most recent week's prior-year value.
- For short lags (target_end_date within 30 days of last observation), a momentum term is
  added: 0.5 * (latest - second_latest). This captures short-term acceleration visible in
  the most recent week's change.
- For long lags (> 30 days), momentum = 0 because recent trend is less reliable over
  longer horizons.
- target_anchor: nearest observation to (target_end_date - 365d) within 7-day tolerance,
  trying offsets 365/364/366 in order.
- recent_anchor: nearest observation to (last_date - 365d) within 7-day tolerance,
  trying offsets 365/364/366 in order.
- Fallbacks: if either or both anchors are missing, prediction = latest + momentum.
- If history has < 2 rows, second_latest = latest so momentum = 0.
- If history is empty, prediction = 0.
- Clip final prediction to max(0, prediction).

Deviation from parent: The parent uses ratio-based scale transfer as primary. This direction
uses additive seasonal difference, which preserves the absolute level of the most recent
observation rather than rescaling a prior-year anchor. This is more robust when prior-year
values are small (avoiding division by near-zero) and better captures level shifts.

Control check trace (long_lag case):
  target_end_date=2024-11-16, last_date=2024-04-27, latest=150, second_latest=190
  lag_days = (2024-11-16 - 2024-04-27).days = 203 > 30, so momentum = 0
  target_anchor: 2024-11-16 - 365d = 2023-11-16 -> nearest 2023-11-18 (373), 2 days away
  recent_anchor: 2024-04-27 - 365d = 2023-04-27 -> nearest 2023-04-29 (110), 2 days away
  prediction = 150 + (373 - 110) + 0 = 413 (finite, nonnegative, exactly 413) ✓
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, tolerance_days=7):
    """Find the row in df whose date is nearest to target_date within tolerance_days."""
    if df.empty:
        return None
    diffs = (df["date"] - target_date).abs()
    idx = diffs.idxmin()
    if diffs[idx] <= pd.Timedelta(days=tolerance_days):
        return df.loc[idx]
    return None


def find_prior_year_row(df, ref_date, tolerance_days=7):
    """
    Find the row in df nearest to (ref_date - 365 days), trying offsets 365, 364, 366.
    Returns the matched row or None.
    """
    for offset in (365, 364, 366):
        target = ref_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, target, tolerance_days)
        if row is not None:
            return row
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest = float(df["admissions"].iloc[-1])

        # second_latest: if fewer than 2 rows, set equal to latest so momentum = 0
        if len(df) >= 2:
            second_latest = float(df["admissions"].iloc[-2])
        else:
            second_latest = latest

        lag_days = (target_end_date - last_date).days

        # Compute momentum
        if lag_days <= 30:
            momentum = 0.5 * (latest - second_latest)
        else:
            momentum = 0.0

        # Find anchors
        target_anchor = find_prior_year_row(df, target_end_date, tolerance_days=7)
        recent_anchor = find_prior_year_row(df, last_date, tolerance_days=7)

        # Compute prediction
        if target_anchor is not None and recent_anchor is not None:
            target_val = float(target_anchor["admissions"])
            recent_val = float(recent_anchor["admissions"])
            prediction = latest + (target_val - recent_val) + momentum
        else:
            # Fallback: latest + momentum (applies when either or both anchors missing)
            prediction = latest + momentum

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```