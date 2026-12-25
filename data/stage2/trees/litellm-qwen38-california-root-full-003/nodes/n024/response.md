

```python
"""
Short-lag persistence for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observed admissions
  value. This is the persistence baseline, which captures the current level without
  dilution from older, less relevant observations.
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Select all rows where |date - anchor| <= 14 days.
  - If 1 or more rows selected: prediction = mean of their admissions.
  - If 0 rows: fall back to nearest single row to anchor.
  - If fewer than 53 total rows: use day-of-year matching with ±10 day tolerance.
  - Final fallback: overall mean of admissions.
- Fallback: if history is empty, prediction = 0.0.

Applicability: For short-lag origins (last observation within 28 days of target),
the most recent value is the best predictor because it is only 1-4 weeks from the
target and captures the current level. For long-lag origins where the last
observation is far from the target, averaging a window around the seasonal anchor
reduces variance from a single noisy week.

Deviation from parent (n011): The short-lag branch now uses the single last
observed value instead of the mean of the last 4 values. The rationale is that
during the rising phase of the flu season, averaging with older (lower) values
dilutes the signal. The persistence baseline (ancestor n000) achieved MAE 525.77
vs. 781.02 for the parent, with the gap attributed to this dilution effect on
the 28 short-lag origins that dominate the score.
"""

import json
import os
import numpy as np
import pandas as pd
from datetime import timedelta


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: persistence (last observed value)
            prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: wider seasonal window around 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Select rows within ±14 days of anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                mask = date_diff_days <= 14
                selected = df[mask]

                if len(selected) >= 1:
                    prediction = float(selected["admissions"].mean())
                else:
                    # No rows within ±14 days: fall back to nearest single row
                    closest_idx = date_diff_days.idxmin()
                    prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±10 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 10
                if mask.sum() > 0:
                    prediction = float(df.loc[mask, "admissions"].mean())
                else:
                    prediction = float(df["admissions"].mean())

    # Enforce nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```