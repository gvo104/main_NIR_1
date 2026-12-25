

```python
#!/usr/bin/env python3
"""
YoY ratio-adjusted seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - latest_date).days, clamped to >= 0.
2. Find the closest history row to target_end_date - 364 days (same week last year).
   If within 28 days, use it as anchor_val; otherwise anchor_val = None.
3. If lag_days > 28 (stale data): prediction = anchor_val (or latest_val if no anchor).
4. If lag_days <= 28 (fresh data):
   a. Find the closest row to latest_date - 364 days (the latest week's prior-year counterpart).
   b. If its admissions (denom) > 0: ratio = latest_val / denom, clipped to [0.25, 4.0].
      prediction = (anchor_val or latest_val) * ratio.
   c. If denom <= 0 or missing: prediction = latest_val.
5. Clamp to finite nonnegative.

Rationale: The pure same-week-last-year lookup (parent, MAE 532.71) discards the
current season's level. When data is fresh, the ratio of the latest observed week
to its own same-week-last-year equivalent estimates how much stronger or weaker
the current year is. Scaling the target anchor by that ratio should reduce error
when year-to-year intensity changes. For stale origins (lag > 28 days), the ratio
is unreliable, so we retain the unadjusted anchor.
"""

import json
import os
import math

import pandas as pd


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
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Find anchor: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx_anchor = diffs.idxmin()
        min_diff_days = diffs.iloc[idx_anchor].days

        if min_diff_days <= 28:
            anchor_val = float(df["admissions"].iloc[idx_anchor])
        else:
            anchor_val = None

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: try ratio adjustment
            # Find closest row to latest_date - 364 days
            latest_last_year = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - latest_last_year).abs()
            idx_denom = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_denom].days

            if min_diff2_days <= 28:
                denom = float(df["admissions"].iloc[idx_denom])
            else:
                denom = 0.0

            if denom > 0:
                ratio = latest_val / denom
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                prediction = latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```