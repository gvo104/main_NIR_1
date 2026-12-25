

```python
"""
Wider seasonal window for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = mean of the last 4 admissions
  values (persistence of current season level).
- If target_lag_days > 28 (long-lag): compute anchor = target_end_date - 364 days.
  Select all rows where |date - anchor| <= 14 days.
  - If 1 or more rows selected: prediction = mean of their admissions.
  - If 0 rows: fall back to nearest single row to anchor.
  - If fewer than 53 total rows: use day-of-year matching with ±10 day tolerance.
  - Final fallback: overall mean of admissions.

Applicability: For long-lag origins where the last observation is far from the target,
averaging a small window around the seasonal anchor reduces variance from a single
noisy week. For short-lag origins, the recent level is the dominant signal.

Deviation from parent: The long-lag branch now averages all observations within
±14 days of the 52-week-ago anchor instead of using only the single closest row.
This implements the planner direction n004-d001 hypothesis that a wider window
produces a more stable seasonal predictor.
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

    # Compute lag between last observation and target
    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28:
        # Short-lag branch: mean of last 4 admissions
        n_recent = min(4, len(df))
        prediction = float(df["admissions"].iloc[-n_recent:].mean())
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