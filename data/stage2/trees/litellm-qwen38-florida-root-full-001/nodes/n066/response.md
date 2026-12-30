

```python
"""
Seasonal-naive long-lag forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Compute gap = (target_end_date - last_observation_date).days
- If gap <= 60 (short lag): prediction = last_value (pure persistence)
- If gap > 60 (long lag):
  - analogue_target = target_end_date - 364 days
  - Find the observation with minimum absolute date difference to analogue_target
    (breaking ties by earlier date)
  - If min difference <= 14 days: prediction = that observation's value
  - Otherwise: prediction = median of all admissions (or 0.0 if none)
- Clamp to >= 0 and finite.

Deviation from parent: The parent used a 50/50 blend of last_value and analogue_value
for long-lag origins. This implementation uses the analogue value alone, based on the
hypothesis that the last observation is stale (>60 days old) and blending introduces
bias toward the wrong seasonal level. Using the same-season analogue alone should
reduce MAE on the seven long-lag origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Fallback: if history is empty, output 0
    if len(df) < 1:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap <= 60:
        # Short lag: pure persistence (single most recent observation)
        prediction = last_value
    else:
        # Long lag: use annual analogue alone
        analogue_target = target_end_date - pd.Timedelta(days=364)

        # Find the row whose date is closest to the analogue target
        # Breaking ties by earlier date
        date_diffs = (df["date"] - analogue_target).abs()

        # Find minimum difference
        min_diff = date_diffs.min()

        # Get all rows with this minimum difference, pick the earliest date
        candidates = df[date_diffs == min_diff]
        idx = candidates["date"].idxmin()

        min_diff_days = min_diff.days
        chosen_value = float(df.loc[idx, "admissions"])

        if min_diff_days <= 14:
            prediction = chosen_value
        else:
            # Fallback: median of all observations
            prediction = float(np.median(df["admissions"].values))

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```