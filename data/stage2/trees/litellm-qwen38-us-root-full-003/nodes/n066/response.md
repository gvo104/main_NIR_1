

```python
#!/usr/bin/env python3
"""
Three-Week Average Level Blend for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days) within 28-day tolerance.
- Short-lag (gap_days <= 28):
    recent_level = mean of the last min(3, n) observations
    w_persist = 0.5 + 0.01 * (28 - gap_days)
    prediction = w_persist * recent_level + (1 - w_persist) * analogue_admissions
  If no analogue: prediction = recent_level
- Long-lag (gap_days > 28): prediction = analogue (or 0.0 if no analogue).
- Fallback: if n < 3, use mean of all available observations as recent_level.
- Clip to nonnegative finite.

Deviation from parent: Replaces the single last observation (last_obs_admissions)
with the mean of the last 3 observations (recent_level) as the persistence component.
This reduces variance from single-week noise. On the 28 short-lag origins where the
seasonal trajectory is relatively smooth, a 3-week average is a more stable estimate
of the current level, lowering MAE.

Control check:
  target_end_date = 2024-11-23, last_obs_date = 2024-11-09, gap_days = 14
  recent_level = mean(1070, 1440, 2516) = 1675.33
  w_persist = 0.5 + 0.01*(28-14) = 0.64
  analogue = 4387 (from 2023-11-25)
  prediction = 0.64*1675.33 + 0.36*4387 ≈ 2651
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        # Compute recent_level: mean of last min(3, n) observations
        k = min(3, n)
        recent_level = float(history["admissions"].iloc[-k:].mean())

        # Find annual analogue: closest row to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        min_diff_days = diffs.loc[idx].days

        if min_diff_days <= 28:
            analogue_admissions = float(history["admissions"].iloc[idx])
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: recency-weighted blend using 3-week average
            if has_analogue:
                w_persist = 0.5 + 0.01 * (28 - gap_days)
                prediction = (
                    w_persist * recent_level
                    + (1 - w_persist) * analogue_admissions
                )
            else:
                prediction = recent_level
        else:
            # Long-lag branch: pure annual analogue
            if has_analogue:
                prediction = analogue_admissions
            else:
                prediction = 0.0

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