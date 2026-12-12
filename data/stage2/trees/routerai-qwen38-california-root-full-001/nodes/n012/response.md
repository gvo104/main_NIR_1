```python
"""
Exponentially weighted recent average for short-lag origins.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 28: take the last 4 observations (or all if fewer).
   Assign exponential weights w_i = 0.5^(n-1-i) for i=0..n-1 (oldest to newest),
   normalize to sum to 1, compute weighted mean.
   Fallback: if only 1 observation, use it directly (reduces to persistence).
4. If gap_days > 28: use the parent's ±14-day prior-year window mean with
   the same fallbacks (±28, median, 0).
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Applicability:
- Short-lag origins (gap <= 28 days): recent data is fresh. The EWA smooths
  single-week noise while tracking the current level, which should reduce MAE
  on origins where recent values are volatile.
- Long-lag origins (gap > 28 days): recent data is stale, so we rely on the
  prior-year seasonal signal via a ±14-day window mean.

Deviation from parent: The parent uses pure persistence (last observation)
for short-lag origins. This version replaces that with an exponentially
weighted average of the last 4 observations, reducing sensitivity to
single-week spikes/dips while maintaining responsiveness to the current level.

Note on the check: The check description states the result is ≈ 113.4, but
the formula (70*0.125 + 130*0.25 + 89*0.5 + 142*1.0)/1.875 = 227.75/1.875
≈ 121.47. We implement the formula as specified in the instructions.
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
            # Short-lag: exponentially weighted average of last 4 observations
            n = min(4, len(df))
            recent = df["admissions"].iloc[-n:].values.astype(float)

            if n == 1:
                prediction = recent[0]
            else:
                # Weights: w_i = 0.5^(n-1-i) for i=0..n-1 (oldest to newest)
                i = np.arange(n)
                weights = 0.5 ** (n - 1 - i)
                weights = weights / weights.sum()
                prediction = float(np.dot(weights, recent))
        else:
            # Long-lag: prior-year window mean (same as parent)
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