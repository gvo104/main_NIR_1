

```python
"""
Long-lag pure calendar-matched seasonal analog.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observation_date).days.
- If target_lag_days <= 28 (short-lag): prediction = the last observation value
  (persistence). Fallback: if the last observation is NaN, use the mean of the
  last 4 available values.
- If target_lag_days > 28 (long-lag): prediction = seasonal_val ONLY (no blend
  with current level). The seasonal value is computed as:
    (a) Find the row closest to target_end_date - 364 days.
        If within 14 days, use that row's value.
        Otherwise, linear interpolation between nearest rows on either side.
        If fewer than 53 rows, use day-of-year matching with wrap-around.
    (b) Fallbacks: if seasonal_val cannot be determined, use last observation,
        then overall mean, then 0.

Applicability: For long-lag origins (>28 days), the last four observations may
come from a different season and add off-season bias to a forecast. Using only
the calendar-matched 52-week-ago value should reduce MAE on the 7 long-lag
origins while leaving the 28 short-lag origins unchanged.

Deviation from parent: The parent blended seasonal (60%) with current level (40%).
This implementation uses the pure seasonal value for long-lag origins, per the
planner direction hypothesis that off-season observations introduce bias.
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

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Compute lag between last observation and target
    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28:
        # Short-lag branch: persistence (last observation)
        last_val = df["admissions"].iloc[-1]
        if pd.isna(last_val):
            n_recent = min(4, len(df))
            valid_recent = df["admissions"].iloc[-n_recent:].dropna()
            if len(valid_recent) > 0:
                prediction = float(valid_recent.mean())
            else:
                prediction = 0.0
        else:
            prediction = float(last_val)
    else:
        # Long-lag branch: pure seasonal value (no current level blend)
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
                # No row within ±14 days: linear interpolation between nearest rows
                before = df[df["date"] < target_minus_52w]
                after = df[df["date"] > target_minus_52w]

                if len(before) > 0 and len(after) > 0:
                    # Linear interpolation
                    date_before = before.iloc[-1]["date"]
                    val_before = float(before.iloc[-1]["admissions"])
                    date_after = after.iloc[0]["date"]
                    val_after = float(after.iloc[0]["admissions"])

                    total_days = (date_after - date_before).days
                    if total_days > 0:
                        frac = (target_minus_52w - date_before).days / total_days
                        seasonal_val = val_before + frac * (val_after - val_before)
                    else:
                        seasonal_val = (val_before + val_after) / 2.0
                elif len(before) > 0:
                    seasonal_val = float(before.iloc[-1]["admissions"])
                elif len(after) > 0:
                    seasonal_val = float(after.iloc[0]["admissions"])
                else:
                    valid_all = df["admissions"].dropna()
                    if len(valid_all) > 0:
                        seasonal_val = float(valid_all.mean())
                    else:
                        seasonal_val = 0.0
        else:
            # Fallback for short history: day-of-year matching with wrap-around
            target_doy = target_end_date.dayofyear
            df_doy = df["date"].dt.dayofyear
            doy_diff = (df_doy - target_doy).abs()
            doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

            mask = doy_diff_wrapped <= 10
            if mask.sum() > 0:
                valid_masked = df.loc[mask, "admissions"].dropna()
                if len(valid_masked) > 0:
                    seasonal_val = float(valid_masked.mean())
                else:
                    seasonal_val = None

            if seasonal_val is None:
                valid_all = df["admissions"].dropna()
                if len(valid_all) > 0:
                    seasonal_val = float(valid_all.mean())
                else:
                    seasonal_val = 0.0

        # Fallbacks if seasonal_val is still None or invalid
        if seasonal_val is None or not np.isfinite(seasonal_val):
            last_val = df["admissions"].iloc[-1]
            if not pd.isna(last_val) and np.isfinite(float(last_val)):
                seasonal_val = float(last_val)
            else:
                valid_vals = df["admissions"].dropna()
                if len(valid_vals) > 0:
                    seasonal_val = float(valid_vals.mean())
                else:
                    seasonal_val = 0.0

        prediction = float(seasonal_val)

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