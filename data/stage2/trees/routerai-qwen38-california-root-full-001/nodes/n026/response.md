```python
"""
Revert short-lag to persistence.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28: prediction = last observation value (pure persistence).
   The rationale is that on short-lag origins (28 of 35 total), the last
   observation is at most 28 days stale and already reflects the current
   trajectory. Smoothing with older weeks (as in the 4-week EWA parent)
   biases the forecast toward different seasonal levels and adds error.
4. If gap_days > 28: use prior-year seasonal signal.
   - cand = target_end_date - 364 days
   - Find all observations within ±14 days of cand; take their mean.
   - If none within ±14, widen to ±28 days.
   - If still none, use overall median of all observations.
5. Fallback for empty history: prediction = 0.
6. Clamp to [0, inf). Write {"prediction": value} to ./working/prediction.json.

Applicability:
- Short-lag origins (gap <= 28 days): persistence is optimal because the
  last observation is fresh and the EWA's weight on older weeks pulls the
  estimate away from the most current level during volatile seasonal
  transitions. Ancestor n000 (pure persistence, MAE 525.77) outperformed
  n012 (4-week EWA, MAE 642.47) by 117 points overall.
- Long-lag origins (gap > 28 days): recent data is stale, so we rely on
  the prior-year seasonal signal via a ±14-day window mean.

Deviation from parent: The parent uses an exponentially weighted average of
the last 4 observations for short-lag origins. This version reverts to pure
persistence (last observation only) for short-lag origins, as directed by
the planner hypothesis.

Check trace:
- target_end_date = 2024-11-23, last_obs_date = 2024-11-09
- gap_days = 14 <= 28, so short-lag branch is taken
- prediction = 142 (the last observation value)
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
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 28:
            # Short-lag: pure persistence (last observation)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag: prior-year window mean
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].mean())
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