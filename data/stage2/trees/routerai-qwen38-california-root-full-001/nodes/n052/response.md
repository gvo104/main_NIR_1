```python
"""
Plain seasonal median for long-lag origins in weekly CA influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: use persistence (last observation's admissions value)
- If gap_days > 28:
  1. Compute seasonal baseline: cand = target_end_date - 364 days.
     Find all history rows with |date - cand| <= 14 days.
     - If count >= 1: prediction = median of those admissions
     - If count == 0: expand to ±28 days
     - If still 0: use overall median of all admissions
  2. Clamp prediction to max(0, prediction). Ensure finite.

This removes the damped ratio scaling (power 0.3, clamped to [0.5, 3.0]) that was
present in the parent n025, which was identified as inflating long-lag predictions
by up to 1.39x. The raw seasonal median is used directly without any multiplicative
adjustment.

No material deviation from the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Persistence: use last observation
            prediction = last_obs_val
        else:
            # Compute seasonal baseline using raw seasonal median (no ratio scaling)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)
            candidates = df[mask_14]

            if len(candidates) >= 1:
                prediction = float(candidates["admissions"].median())
            else:
                # Fallback: expand to ±28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Fallback: overall median
                    prediction = float(df["admissions"].median())

            # Clamp to nonnegative
            prediction = max(0.0, prediction)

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