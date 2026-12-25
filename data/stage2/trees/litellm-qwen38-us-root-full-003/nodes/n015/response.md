

```python
#!/usr/bin/env python3
"""
Equal-Weight Blend of Persistence and Seasonal Naive for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Find the annual analogue: the row in history closest to (target_end_date - 364 days).
- Short-lag (gap_days <= 28): prediction = 0.5 * last_obs_admissions + 0.5 * analogue_admissions
- Long-lag (gap_days > 28): prediction = analogue_admissions
- Fallback: if no analogue row exists within 28 days of target_end_date - 364 days,
  use last_obs_admissions for short-lag and 0.0 for long-lag.
- Clip to nonnegative.

Applicability: This hedge between the current level (persistence) and the seasonal
analogue (year-over-year) avoids over-extrapolation of a spurious trend that Holt's
method produces. The persistence baseline (MAE 6332) is more reliable than Holt's
extrapolation (MAE 10488), and blending with the seasonal naive adds the year-over-year
signal that persistence alone discards.

Deviation from parent: Replaces Holt's double exponential smoothing with a simple
equal-weight blend of the last observation and the annual analogue. The long-lag
branch (pure annual analogue) is preserved from the parent.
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
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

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
            # Short-lag branch: blend persistence and seasonal naive
            if has_analogue:
                prediction = 0.5 * last_obs_admissions + 0.5 * analogue_admissions
            else:
                prediction = last_obs_admissions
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