

```python
"""
Seasonal-current blend for long-lag origins.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observation value
  (persistence). Fallback: if the last observation is NaN, use the mean of the
  last 4 available values.
- If target_lag_days > 28 (long-lag): blend the seasonal value (60%) with the
  current season's recent level (40%):
    (a) seasonal_val: find the row closest to target_end_date - 364 days.
        If within 14 days, use that row's value. Otherwise, mean of nearest
        rows on either side. If fewer than 53 rows, use day-of-year matching.
    (b) current_level: mean of the last min(4, len(df)) observations.
    (c) prediction = 0.6 * seasonal_val + 0.4 * current_level.
    Fallbacks: if seasonal_val cannot be determined, use current_level alone.
    If current_level has fewer than 1 valid observation, use seasonal_val alone.

Applicability: For long-lag origins (>28 days), the 52-weeks-ago value is
biased when the current season intensity differs from last year's. Blending
the seasonal value (60%) with the current season's recent level (40%) reduces
this bias. Expected effect: MAE reduction on the 7 long-lag origins (20% of
total), where the unadjusted seasonal value may over- or under-forecast.

No material deviation from the planner direction.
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
        # Short-lag branch: persistence (last observation)
        last_val = df["admissions"].iloc[-1]
        if pd.isna(last_val):
            # Fallback: mean of last 4 available values
            n_recent = min(4, len(df))
            prediction = float(df["admissions"].iloc[-n_recent:].mean())
        else:
            prediction = float(last_val)
    else:
        # Long-lag branch: blend seasonal value with current level

        # (a) Compute seasonal_val using 52-weeks-ago logic
        target_minus_52w = target_end_date - timedelta(days=364)
        seasonal_val = None

        if len(df) >= 53:
            # Main path: find the row closest to target_minus_52w
            date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
            closest_idx = date_diff_days.idxmin()
            closest_diff = int(date_diff_days.loc[closest_idx])

            if closest_diff <= 14:
                seasonal_val = float(df.loc[closest_idx, "admissions"])
            else:
                # No row within ±14 days: use mean of nearest rows on either side
                before = df[df["date"] < target_minus_52w]
                after = df[df["date"] > target_minus_52w]

                if len(before) > 0 and len(after) > 0:
                    val_before = float(before.iloc[-1]["admissions"])
                    val_after = float(after.iloc[0]["admissions"])
                    seasonal_val = (val_before + val_after) / 2.0
                elif len(before) > 0:
                    seasonal_val = float(before.iloc[-1]["admissions"])
                elif len(after) > 0:
                    seasonal_val = float(after.iloc[0]["admissions"])
                else:
                    seasonal_val = float(df["admissions"].mean())
        else:
            # Fallback for short history: day-of-year matching with wrap-around
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear
            doy_diff = (df_doy - target_doy).abs()
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            mask = doy_diff_wrapped <= 10
            if mask.sum() > 0:
                seasonal_val = float(df.loc[mask, "admissions"].mean())
            else:
                seasonal_val = float(df["admissions"].mean())

        # (b) Compute current_level = mean of last min(4, len(df)) observations
        n_recent = min(4, len(df))
        recent_vals = df["admissions"].iloc[-n_recent:]
        valid_recent = recent_vals.dropna()

        if len(valid_recent) >= 1:
            current_level = float(valid_recent.mean())
        else:
            current_level = None

        # (c) Blend
        if seasonal_val is not None and current_level is not None:
            prediction = 0.6 * seasonal_val + 0.4 * current_level
        elif seasonal_val is not None:
            prediction = seasonal_val
        elif current_level is not None:
            prediction = current_level
        else:
            prediction = 0.0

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