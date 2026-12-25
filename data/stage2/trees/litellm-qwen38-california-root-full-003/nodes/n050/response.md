

```python
"""
Damped momentum persistence for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag) and len(df) >= 2:
  prediction = last_admissions + 0.5 * (last_admissions - prev_admissions).
  This adds half the most recent week-over-week change to the persistence
  baseline, capturing 2-week momentum during flu season trends.
- If target_lag_days <= 28 but len(df) == 1:
  prediction = last_admissions (pure persistence fallback).
- If target_lag_days > 28 (long-lag): use seasonal window logic
  (mean of rows within ±14 days of target_end_date - 364 days;
  fallback to nearest row; further fallback to overall mean).
- If history is empty: prediction = 0.0.
- Clamp to nonnegative and finite.

Applicability: During the rising phase of the flu season, the last observed
value alone tends to underestimate the target because admissions are still
increasing. The momentum term (0.5 × last WoW change) partially corrects for
this by projecting the recent trajectory forward. During the falling phase,
it partially corrects over-prediction. The damping factor of 0.5 prevents
over-extrapolation of short-term noise.

Deviation from parent (n011): The short-lag branch now adds 0.5× the last
week-over-week delta to the persistence value, rather than using the raw
last value. This is motivated by the observation that during active flu
seasons, admissions are in a trend and a pure level forecast is systematically
biased in the wrong direction.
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
            # Short-lag branch: damped momentum persistence
            if len(df) >= 2:
                last_admissions = float(df["admissions"].iloc[-1])
                prev_admissions = float(df["admissions"].iloc[-2])
                delta = last_admissions - prev_admissions
                prediction = last_admissions + 0.5 * delta
            else:
                # Single observation: pure persistence fallback
                prediction = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal window around 52-week-ago anchor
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