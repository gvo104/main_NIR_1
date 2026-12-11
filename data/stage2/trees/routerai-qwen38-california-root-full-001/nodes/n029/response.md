```python
"""
Mean-based prior-year window for long-lag influenza forecasting.

Mechanism:
1. Read history.csv and task.json.
2. Compute gap_days = (target_end_date - last_observation_date).days.
3. If gap_days <= 28: use persistence (last observation's admissions value).
4. If gap_days > 28: compute cand = target_end_date - 364 days.
   Find all observations within ±14 days of cand.
   - If any exist: prediction = arithmetic mean of their admissions values.
   - Fallback 1: widen to ±28 days, take mean.
   - Fallback 2: overall median of all admissions.
   - Fallback 3: 0.
5. Clamp to [0, inf), ensure finite. Write to ./working/prediction.json.

Rationale:
The parent uses the MAX of observations within ±21 days of the prior-year date,
which selects the single highest week and introduces upward bias when the target
week does not coincide exactly with the prior-year peak. The arithmetic mean of
observations within ±14 days provides a more stable central-tendency estimate,
as evidenced by n005's lower MAE (516.0 vs 559.4).

Deviation from parent: Replaced max(±21 days) with mean(±14 days), and fallback
widened from ±35 to ±28 days (also using mean instead of max).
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
            # Seasonal branch: use prior-year mean window
            cand = target_end_date - pd.Timedelta(days=364)
            diff = (df["date"] - cand).abs()

            # Primary: mean of all observations within ±14 days of cand
            mask_14 = diff <= pd.Timedelta(days=14)
            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].mean())
            else:
                # Fallback 1: widen to ±28 days, take mean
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