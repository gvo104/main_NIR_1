```python
"""
Prior-year peak-week selection for long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: use persistence (last observation's admissions value).
4. If gap_days > 28: compute cand = target_end_date - 364 days.
   Find all observations within ±21 days of cand.
   - If any exist: prediction = max of their admissions values.
   - Fallback 1: widen to ±35 days, take max.
   - Fallback 2: overall median.
   - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
Influenza seasons have a sharp 1-2 week peak. When the target week falls near
the seasonal peak (Nov-Jan), the mean of a ±14-day window dilutes the peak
with lower pre/post values, biasing the forecast downward. Selecting the
maximum observation within ±21 days of target_end_date - 364 days better
estimates the peak-week level, reducing under-prediction on long-lag origins
whose target coincides with the seasonal peak.

Deviation from parent: The parent uses the MEAN of observations within ±14 days
of the prior-year date. This version uses the MAX within ±21 days, which better
captures the sharp peak of influenza seasons. The window is also slightly wider
(±21 vs ±14) to ensure the peak week is captured even with date misalignment.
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
            # Seasonal branch: use prior-year peak-week max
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