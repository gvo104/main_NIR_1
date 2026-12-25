

```python
"""
Short-lag seasonal proportionality for weekly NY influenza admissions.

Mechanism:
  - Read task.json and history.csv, parse dates, sort by date.
  - If history is empty, write 0.
  - Compute gap_days = (target_end_date - last_date).days.
  - Short-lag branch (gap_days <= 28):
      * T = admissions at the closest history date to (target_end_date - 364 days)
      * C = admissions at the closest history date to (last_date - 364 days)
      * If equidistant, choose the earlier date.
      * If C is finite and C > 0: ratio = T / C, clamp to [0.25, 4.0], prediction = last_val * ratio
      * Fallback (C missing, zero, or nonfinite): prediction = last_val
  - Long-lag branch (gap_days > 28):
      * prediction = admissions at the closest history date to (target_end_date - 364 days)
      * Fallback: last_val
  - Clamp to max(0.0, prediction), write finite JSON.

Rationale:
  The parent (n001) uses pure persistence for short-lag origins (gap <= 28 days),
  which discards the prior-year seasonal shape. This direction uses a relative
  year-over-year ratio: the target's prior-year value divided by the current
  week's prior-year same-week value, applied to the last observed value.
  This captures seasonal shape and current intensity, producing origin-specific
  forecasts rather than repeated persistence.

Control check (sample n026-d000):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 days (short-lag)
  - T_date = 2024-11-23 - 364 = 2023-11-25 -> T = 178
  - C_date = 2024-11-09 - 364 = 2023-11-09 -> closest is 2023-11-11 -> C = 88
  - ratio = 178/88 = 2.0227..., clamped to [0.25, 4.0] -> 2.0227
  - prediction = 55 * 2.0227 = 111.25
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest(df, target_date):
    """Find the row in df closest to target_date. If equidistant, choose earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    if len(candidates) > 1:
        candidates = candidates.sort_values("date")
        return candidates.iloc[0]
    return candidates.iloc[0]


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            # Short-lag branch: seasonal proportionality
            t_target = target_end_date - pd.Timedelta(days=364)
            c_target = last_date - pd.Timedelta(days=364)

            t_row = find_closest(df, t_target)
            c_row = find_closest(df, c_target)

            T = float(t_row["admissions"])
            C = float(c_row["admissions"])

            if np.isfinite(C) and C > 0:
                ratio = T / C
                ratio = max(0.25, min(4.0, ratio))
                prediction = last_val * ratio
            else:
                prediction = last_val
        else:
            # Long-lag branch: single closest observation to seasonal anchor
            anchor = target_end_date - pd.Timedelta(days=364)
            row = find_closest(df, anchor)
            prediction = float(row["admissions"])

    # Clamp to nonnegative and ensure finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```