```python
"""
Same-season year-over-year ratio forecaster for weekly California influenza hospital admissions.

Mechanism:
- For short lags (lead <= 28 days): Compute the year-over-year seasonal ratio between
  the target week's prior-year counterpart and the latest observation's prior-year
  counterpart. Apply this ratio to the latest observation to capture week-over-week
  epidemic motion within the same seasonal phase.
- For long lags (lead > 28 days): Use a stale fallback that finds the nearest released
  observation to the target's prior-year equivalent (within 28 days), or falls back
  to the latest observation value.

Applicability: Any non-empty history with at least one dated observation.
Fallback: If history is empty, output 0. If denominator is zero or required rows
are missing, use last_val.

No learned parameters. Pure calendar-date-based seasonal ratio.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, anchor_date, max_gap_days=None):
    """Find the row in df nearest to anchor_date by minimum absolute date gap.
    Tie-breaking: later date wins.
    If max_gap_days is specified and the minimum gap exceeds it, return None.
    """
    if df.empty:
        return None

    gaps = (df["date"] - anchor_date).abs()
    min_gap = gaps.min()

    if max_gap_days is not None and min_gap > pd.Timedelta(days=max_gap_days):
        return None

    candidates = df[gaps == min_gap]
    best = candidates.loc[candidates["date"].idxmax()]
    return best


def pick_best(row1, anchor1, row2, anchor2):
    """Given two candidate rows and their respective anchors, pick the one with
    smaller gap. Tie-break by later date. Returns (value, row) or (None, None)."""
    if row1 is None and row2 is None:
        return None, None
    if row1 is None:
        return float(row2["admissions"]), row2
    if row2 is None:
        return float(row1["admissions"]), row1

    gap1 = abs(row1["date"] - anchor1)
    gap2 = abs(row2["date"] - anchor2)

    if gap1 < gap2:
        return float(row1["admissions"]), row1
    elif gap2 < gap1:
        return float(row2["admissions"]), row2
    else:
        # Tie: later date wins
        if row1["date"] >= row2["date"]:
            return float(row1["admissions"]), row1
        else:
            return float(row2["admissions"]), row2


def main():
    os.makedirs("./working", exist_ok=True)

    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    try:
        df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    except Exception:
        prediction = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    if df.empty:
        prediction = 0.0
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Identify the row with the maximum date (last observation)
    last_idx = df["date"].idxmax()
    last_date = df.loc[last_idx, "date"]
    last_val = float(df.loc[last_idx, "admissions"])

    lead = (target_end_date - last_date).days

    if lead > 28:
        # Stale fallback: find nearest released row to target's prior-year equivalent
        anchor1 = target_end_date - pd.Timedelta(days=364)
        anchor2 = target_end_date - pd.Timedelta(days=371)

        row1 = find_nearest_row(df, anchor1, max_gap_days=28)
        row2 = find_nearest_row(df, anchor2, max_gap_days=28)

        val, _ = pick_best(row1, anchor1, row2, anchor2)
        if val is not None:
            prediction = val
        else:
            prediction = last_val
    else:
        # Short lag: year-over-year ratio
        target_anchor1 = target_end_date - pd.Timedelta(days=364)
        target_anchor2 = target_end_date - pd.Timedelta(days=371)
        last_anchor1 = last_date - pd.Timedelta(days=364)
        last_anchor2 = last_date - pd.Timedelta(days=371)

        # Find nearest rows for target anchors
        row_t1 = find_nearest_row(df, target_anchor1)
        row_t2 = find_nearest_row(df, target_anchor2)
        y_target, _ = pick_best(row_t1, target_anchor1, row_t2, target_anchor2)

        # Find nearest rows for last anchors
        row_l1 = find_nearest_row(df, last_anchor1)
        row_l2 = find_nearest_row(df, last_anchor2)
        y_last, _ = pick_best(row_l1, last_anchor1, row_l2, last_anchor2)

        if y_target is not None and y_last is not None and y_last > 0:
            ratio = y_target / y_last
            ratio = max(0.0, min(4.0, ratio))
            prediction = last_val * ratio
        else:
            prediction = last_val

    # Coerce to finite nonnegative float
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```