

```python
#!/usr/bin/env python3
"""
Multiplicative seasonal analogue with capped ratio for weekly Texas influenza
hospital admissions.

Mechanism:
- Compute target_anchor: nearest observation to (target_end_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Compute recent_anchor: nearest observation to (last_date - 365 days) within 7-day tolerance,
  trying offsets 365, 364, 366 in order.
- Compute ratio = target_anchor_value / recent_anchor_value.
- Clip ratio to [1/3, 3.0] to prevent extreme over/under-predictions caused by
  timing mismatches or anomalous reporting weeks (especially in long-lag origins
  where spring-to-fall ratios can reach 3-10x).
- Prediction = latest_admission * clipped_ratio.
- Fallbacks:
  * If recent_anchor_value == 0 (division undefined): use target_anchor_value if > 0, else latest.
  * If latest == 0 but both anchors valid with target > 0: use target_anchor_value.
  * If only target_anchor exists: use target_anchor_value when latest == 0, else latest.
  * If neither anchor exists: use latest if present, else median of all admissions.
- Clip final prediction to 0.

Control check trace:
  issue_date=2024-11-06, target_end_date=2024-11-16, last_date=2024-04-27, latest=150
  target_anchor: 2024-11-16 - 365d = 2023-11-17 -> nearest is 2023-11-18 (373), 1 day away
  recent_anchor: 2024-04-27 - 365d = 2023-04-27 -> nearest is 2023-04-29 (110), 2 days away
  raw_ratio = 373/110 ≈ 3.391, clipped to 3.0
  prediction = 150 * 3.0 = 450.0 (matches expected)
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


def find_anchor(df, base_date):
    """Try offsets 365, 364, 366 and return the first nearest row within 7 days."""
    for offset in (365, 364, 366):
        anchor_date = base_date - pd.Timedelta(days=offset)
        row = find_nearest_row(df, anchor_date, tolerance_days=7)
        if row is not None:
            return row
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # Safety: only use observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Find target_anchor: nearest row to target_end_date - ~365 days
        target_anchor = find_anchor(df, target_end_date)
        # Find recent_anchor: nearest row to last_date - ~365 days
        recent_anchor = find_anchor(df, last_date)

        if target_anchor is not None and recent_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            recent_anchor_value = float(recent_anchor["admissions"])

            if recent_anchor_value > 0:
                if latest_admission > 0 and target_anchor_value > 0:
                    # Main multiplicative branch with ratio clipping
                    raw_ratio = target_anchor_value / recent_anchor_value
                    clipped_ratio = max(1.0 / 3.0, min(3.0, raw_ratio))
                    prediction = latest_admission * clipped_ratio
                elif target_anchor_value > 0:
                    # latest == 0 but prior-year target week had activity
                    prediction = target_anchor_value
                else:
                    # target_anchor_value == 0
                    prediction = latest_admission
            else:
                # recent_anchor_value == 0, cannot form ratio
                if target_anchor_value > 0:
                    prediction = target_anchor_value
                else:
                    prediction = latest_admission
        elif target_anchor is not None:
            target_anchor_value = float(target_anchor["admissions"])
            if latest_admission == 0 and target_anchor_value > 0:
                prediction = target_anchor_value
            else:
                prediction = latest_admission
        elif recent_anchor is not None:
            prediction = latest_admission
        else:
            prediction = float(df["admissions"].median())

        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```