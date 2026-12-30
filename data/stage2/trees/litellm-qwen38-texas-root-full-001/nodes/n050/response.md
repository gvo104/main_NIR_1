

```python
"""
Short-lag positive-slope persistence with multi-year seasonal fallback.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days:
  Compute a weekly slope from the most recent observations. If the slope is positive,
  add 50% of the slope to the latest observation (extrapolating one week). If nonpositive,
  use flat persistence (latest observation).
  - If at least 3 recent finite rows exist and the date span covers > 0 days,
    slope = (v0 - v_minus2) / ((d0 - d_minus2).days / 7)
  - Else if at least 2 rows and span > 0, slope = (v0 - v_minus1) / ((d0 - d_minus1).days / 7)
  - Else slope = 0
- If the gap is > 21 days: use multi-year seasonal median (pool observations from
  prior years at the same calendar period within 14 days, take median).
  Fallback to last observation if pool is empty.

Rationale:
During influenza upturns, the last observation underpredicts the next week because
the epidemic is still rising. Adding half the recent weekly slope captures part of
the upward momentum without over-extrapolating. For long-lag origins where the last
observation is stale, the multi-year seasonal median provides a better anchor.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def _multi_year_median(df, target_end_date, fallback_val=None):
    """Pool observations from multiple prior years at the same calendar period
    and return their median. Falls back to fallback_val or 0 if pool is empty."""
    pool = []

    for offset in [1, 2, 3]:
        anchor_date = target_end_date - pd.DateOffset(years=offset)
        diffs = (df["date"] - anchor_date).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidates = df[mask]

        for _, row in candidates.iterrows():
            if pd.notna(row["admissions"]):
                pool.append(float(row["admissions"]))

    if len(pool) > 0:
        return max(0.0, float(np.median(pool)))

    if fallback_val is not None and np.isfinite(fallback_val):
        return max(0.0, float(fallback_val))

    return 0.0


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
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
        prediction = _multi_year_median(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            # Short-lag: slope-based adjustment
            # Get the latest 3 finite rows
            finite_rows = df[df["admissions"].notna()].tail(3).reset_index(drop=True)

            if len(finite_rows) >= 3:
                d_minus2 = finite_rows["date"].iloc[0]
                v_minus2 = float(finite_rows["admissions"].iloc[0])
                d_minus1 = finite_rows["date"].iloc[1]
                v_minus1 = float(finite_rows["admissions"].iloc[1])
                span_days = (d0 - d_minus2).days
                if span_days > 0:
                    slope = (v0 - v_minus2) / (span_days / 7.0)
                else:
                    # Fallback to 2-row slope
                    span_days_1 = (d0 - d_minus1).days
                    if span_days_1 > 0:
                        slope = (v0 - v_minus1) / (span_days_1 / 7.0)
                    else:
                        slope = 0.0
            elif len(finite_rows) >= 2:
                d_minus1 = finite_rows["date"].iloc[0]
                v_minus1 = float(finite_rows["admissions"].iloc[0])
                span_days_1 = (d0 - d_minus1).days
                if span_days_1 > 0:
                    slope = (v0 - v_minus1) / (span_days_1 / 7.0)
                else:
                    slope = 0.0
            else:
                slope = 0.0

            if slope > 0:
                prediction = max(0.0, v0 + 0.5 * slope)
            else:
                prediction = max(0.0, v0)
        else:
            # Long-lag: multi-year seasonal median
            prediction = _multi_year_median(df, target_end_date, v0)

    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```