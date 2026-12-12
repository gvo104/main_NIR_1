```python
"""
Multi-week prior-year window for long-lag seasonal estimate.

Mechanism:
1. Compute gap_days = (target_end_date - last_observation_date).days.
2. If gap_days <= 28: use persistence (last observation's admissions value).
3. If gap_days > 28: compute cand = target_end_date - 364 days, then take
   the mean of all observations within ±14 days of cand.
   Fallback: widen to ±28 days and take mean; if still none, use overall
   median; if history empty, prediction = 0.
4. Clamp to nonnegative finite.

Applicability:
- Short-lag origins (gap <= 28 days): recent data is fresh, so the last
  observation is a reasonable point forecast (persistence).
- Long-lag origins (gap > 28 days): recent data is stale (months old),
  so we rely on the prior-year seasonal signal. Averaging a ±14-day window
  around the same-week-last-year date reduces variance compared to the
  parent's single-nearest-week pick, smoothing out single-week anomalies.

Deviation from parent: The parent always selects the single nearest
observation to target_end_date - 364 (within 7 days). This version adds
a persistence branch for short-lag origins and replaces the single-point
seasonal estimate with a window mean (±14 days), directly targeting the
variance reduction hypothesis for the 7 long-lag origins.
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
            # Persistence: recent data is fresh enough to use directly
            prediction = last_obs_admissions
        else:
            # Seasonal branch: use prior-year window mean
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