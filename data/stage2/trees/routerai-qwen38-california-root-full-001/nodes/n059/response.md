```python
"""
Mean prior-year window for long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: prediction = float(df['admissions'].iloc[-1]) (persistence).
4. If gap_days > 28:
   - Compute cand = target_end_date - 364 days.
   - Find all observations with |date - cand| <= 21 days.
   - If any exist: prediction = mean of their admissions.
   - Fallback 1: widen to ±35 days, take mean.
   - Fallback 2: overall median of all admissions.
   - Fallback 3: 0.0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent used max of prior-year observations within a window, which selects the
single highest week (an upper bound rather than a central estimate). Using the
mean provides a more stable central estimate. Ancestor n005 (mean of ±14-day
window, MAE 516.05) outperformed n013 (max of ±21-day window, MAE 559.4) on
the 7 long-lag origins.

Deviation from parent: The parent uses a 50/50 blend for short-lag and max for
long-lag. This version uses pure persistence for short-lag and mean for long-lag,
as specified by direction n028-d001.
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

    # Read and sort history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag branch: persistence
            prediction = last_obs_admissions
        else:
            # Long-lag branch: mean of prior-year observations within window
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±21 days of cand
            mask_21 = diff <= pd.Timedelta(days=21)
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].mean())
            else:
                # Fallback 1: widen to ±35 days, take mean
                mask_35 = diff <= pd.Timedelta(days=35)
                if mask_35.any():
                    prediction = float(df.loc[mask_35, "admissions"].mean())
                else:
                    # Fallback 2: overall median
                    prediction = float(df["admissions"].median())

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