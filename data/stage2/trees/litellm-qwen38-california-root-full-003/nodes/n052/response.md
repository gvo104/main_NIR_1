

```python
"""
Short-lag seasonal blend for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag):
  a. Compute anchor_date = target_end_date - 364 days (52 weeks ago).
  b. Find the row with minimum absolute day difference to anchor_date.
  c. If found within 21 days: prediction = 0.5 * last_obs + 0.5 * anchor_value.
  d. If not found: prediction = float(last_obs) (persistence fallback).
- If target_lag_days > 28 (long-lag): single closest observation to
  (target_end_date - 364 days). If len < 53, use day-of-year ±14 fallback;
  if no match, use overall mean.
- Fallback: if history empty, prediction = 0.0.
- Enforce nonnegative and finite.

Applicability: For short-lag origins where the last observation is close to the
target, the 52-week seasonal anchor captures the target week's expected flu level
better than pure persistence, especially during the rising phase of the season.
Blending 50/50 with the last observation incorporates year-over-year signal while
retaining recency. For long-lag origins, the single closest observation to the
52-week-ago anchor captures the sharp influenza peak signal.

Deviation from parent: The short-lag branch now blends the last observation with
the 52-week seasonal anchor (50/50) instead of using pure persistence. The parent
used persistence for short-lag, which underestimates the target when the flu season
is rising (e.g., last_obs=142 but 52-weeks-ago=459, true target likely much higher
than 142).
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

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute lag between last observation and target
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 28:
            # Short-lag branch: blend last observation with 52-week seasonal anchor
            last_obs = float(df["admissions"].iloc[-1])
            anchor_date = target_end_date - timedelta(days=364)

            # Find row with minimum absolute day difference to anchor_date
            date_diff_days = (df["date"] - anchor_date).dt.days.abs()
            closest_idx = date_diff_days.idxmin()
            min_diff = date_diff_days.loc[closest_idx]

            if min_diff <= 21:
                anchor_value = float(df.loc[closest_idx, "admissions"])
                prediction = 0.5 * last_obs + 0.5 * anchor_value
            else:
                # Persistence fallback if seasonal anchor not found within 21 days
                prediction = last_obs
        else:
            # Long-lag branch: single closest observation to 52-week-ago anchor
            anchor = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Find the single row closest to anchor
                date_diff_days = (df["date"] - anchor).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                prediction = float(df.loc[closest_idx, "admissions"])
            else:
                # Fallback for short history: day-of-year matching with ±14 day tolerance
                target_doy = target_end_date.dayofyear
                df_doy = df["date"].dt.dayofyear
                doy_diff = (df_doy - target_doy).abs()
                doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                mask = doy_diff_wrapped <= 14
                if mask.sum() > 0:
                    # Select the single closest match within the tolerance
                    closest_in_mask = doy_diff_wrapped[mask].idxmin()
                    prediction = float(df.loc[closest_in_mask, "admissions"])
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