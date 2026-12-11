```python
"""
Pure persistence short-lag with prior-year median-of-3 long-lag.

Mechanism:
- Compute gap_days = (target_end_date - last_observation_date).days
- If gap_days <= 28: prediction = last_obs_val (pure persistence).
  If no observations: prediction = 0.
- If gap_days > 28: cand = target_end_date - 364 days.
  Collect all observations within 14 days of cand (inclusive).
  If count >= 1: prediction = median of those admissions values.
  If count == 0: expand to 28 days; if still 0: use overall median of all admissions;
  if history empty: 0.
- Clip to [0, inf]; if not finite, set to 0.

Applicability: For short-lag origins (gap <= 28 days), pure persistence (last observation)
recovers the n004 advantage by avoiding systematic under-forecasting during ramp-up that
the weighted average introduced. For long-lag origins (gap > 28 days), the median of up to
3 prior-year observations within 14 days of the candidate date reduces sensitivity to a
single anomalous week while preserving the seasonal signal.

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
            # Pure persistence: use last observation
            prediction = last_obs_val
        else:
            # Prior-year median
            cand = target_end_date - pd.Timedelta(days=364)

            diff = (df["date"] - cand).abs()
            mask_14 = diff <= pd.Timedelta(days=14)

            if mask_14.any():
                prediction = float(df.loc[mask_14, "admissions"].median())
            else:
                # Expand to 28 days
                mask_28 = diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    prediction = float(df.loc[mask_28, "admissions"].median())
                else:
                    # Overall median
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