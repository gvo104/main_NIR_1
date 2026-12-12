```python
"""
Pure persistence for short-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28 (short-lag branch):
   - prediction = last_obs_admissions (pure persistence, no blending).
4. If gap_days > 28 (long-lag branch, same as parent):
   - Compute cand = target_end_date - 364 days.
   - Find all observations within ±21 days of cand.
     - If any exist: prediction = max of their admissions values.
     - Fallback 1: widen to ±35 days, take max.
     - Fallback 2: overall median.
     - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent (n028) blended the last observation with the prior-year same-week
value at 50/50 for short-lag origins. This added noise because the prior-year
value often comes from a different seasonal phase magnitude (e.g., 459 vs 142
in the control case), inflating the forecast well above the actual target.
Ancestor n005 (MAE 516.05) used pure persistence for short-lag and outperformed
the parent (MAE 549.7). Since 28 of 35 origins are short-lag, reverting to
pure persistence should reduce overall MAE by roughly 20-30 points.

Deviation from parent: The short-lag branch no longer blends with the
prior-year same-week value; it simply uses the last observed admission count.
The long-lag branch is unchanged.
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
            # Short-lag branch: pure persistence
            prediction = last_obs_admissions
        else:
            # Long-lag branch: use prior-year peak-week max (same as parent)
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: max of all observations within ±21 days of cand
            mask_21 = diff <= pd.Timedelta(days=21)
            if mask_21.any():
                prediction = float(df.loc[mask_21, "admissions"].max())
            else:
                # Fallback 1: widen to ±35 days, take max
                mask_35 = diff <= pd.Timedelta(days=35)
                if mask_35.any():
                    prediction = float(df.loc[mask_35, "admissions"].max())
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