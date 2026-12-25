

```python
"""
Long-lag intensity-scaled seasonal anchor for weekly NY influenza admissions.

Mechanism:
  - If gap between last observed date and target_end_date <= 28 days:
    prediction = last_val (persistence).
  - If gap > 28 days (long-lag branch):
    a. S = admissions value at the observation closest to (target_end_date - 364 days).
       If history is empty, fallback = last_val (handled above).
    b. P = admissions value at the observation closest to (last_date - 364 days).
       If equidistant, choose the earlier date.
       If P is missing, zero, or nonfinite, fallback = S.
    c. ratio = last_val / P, clamped to [0.25, 4.0].
    d. scale = sqrt(ratio).
    e. prediction = S * scale.
  - Clamp to max(0.0, prediction) and ensure finiteness.

Rationale:
  The parent uses only the closest prior-year target week as a fixed anchor.
  This direction multiplies the anchor by a damped same-date intensity ratio
  (latest released observation vs. its prior-year counterpart) to make
  long-lag forecasts origin-specific when season intensity shifts.
  The sqrt damping prevents extreme ratio values from dominating.

Control check (sample n026):
  - target_end_date = 2024-11-16, last_date = 2024-04-27, gap = 203 > 28
  - S: closest to 2024-11-16 - 364 = 2023-11-18 -> value 123
  - P: closest to 2024-04-27 - 364 = 2023-04-29 -> value 37
  - ratio = 163/37 = 4.405 -> clamped to 4.0
  - scale = sqrt(4.0) = 2.0
  - prediction = 123 * 2.0 = 246.0
"""

import json
import math
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            prediction = last_val
        else:
            # Long-lag branch
            # S: closest observation to target_end_date - 364 days
            anchor_s = target_end_date - pd.Timedelta(days=364)
            diffs_s = (df["date"] - anchor_s).abs()
            idx_s = diffs_s.idxmin()
            S = float(df["admissions"].iloc[idx_s])

            # P: closest observation to last_date - 364 days
            anchor_p = last_date - pd.Timedelta(days=364)
            diffs_p = (df["date"] - anchor_p).abs()
            min_diff = diffs_p.min()
            candidates = df[diffs_p == min_diff]

            if len(candidates) > 1:
                # Equidistant: choose the earlier date
                candidates = candidates.sort_values("date")
                idx_p = candidates.index[0]
            else:
                idx_p = diffs_p.idxmin()

            P = float(df["admissions"].iloc[idx_p])

            # Check if P is valid (not missing, not zero, not nonfinite)
            if not np.isfinite(P) or P == 0.0:
                prediction = S
            else:
                ratio = last_val / P
                ratio = max(0.25, min(4.0, ratio))
                scale = math.sqrt(ratio)
                prediction = S * scale

    # Clamp to nonnegative and ensure finiteness
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```