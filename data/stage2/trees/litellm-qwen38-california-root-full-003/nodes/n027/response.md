

```python
"""
Seasonal Window Average for Long-Lag with Linear Trend for Short-Lag

Mechanism:
- Short-lag (target_lag_days <= 28): OLS linear regression on last 6 observations
  (minimum 3), extrapolated to the correct future position matching target_end_date.
  Specifically, steps = max(1, target_lag_days // 7), predict at x = n + (steps - 1).
- Long-lag (target_lag_days > 28): Compute anchor_date = target_end_date - 364 days.
  Select all history rows where |date - anchor_date| <= 7 days and take their mean.
  If no rows within ±7 days, expand to ±14 days and take the mean.
  If still no rows, fall back to the parent's seasonal naive logic: nearest row,
  mean of nearest rows on either side, or overall mean.
  For history with fewer than 53 rows, use day-of-year matching with ±10 day wrap-around.

Applicability:
- The window average reduces variance in the seasonal anchor estimate compared to
  using a single point 52 weeks prior, while preserving the seasonal signal.
- This is particularly beneficial for the 7 long-lag origins where the parent
  uses a single-point seasonal naive.

Deviation from planner direction: None. The implementation follows the direction
exactly: ±7 day window first, then ±14 day expansion, then fallback.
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

    last_obs_date = df["date"].iloc[-1]
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 28 and len(df) >= 3:
        # Short-lag: linear trend extrapolation on last 6 (or fewer, min 3)
        n = min(6, len(df))
        recent = df.iloc[-n:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(n, dtype=float)

        # OLS: y = intercept + slope * x
        slope, intercept = np.polyfit(x, y, 1)

        # Corrected horizon: extrapolate to match target_end_date
        steps = max(1, target_lag_days // 7)
        predict_x = n + (steps - 1)
        prediction = intercept + slope * predict_x
    else:
        # Long-lag or insufficient data: seasonal window average
        if len(df) >= 3:
            anchor_date = target_end_date - timedelta(days=364)
            date_diff = (df["date"] - anchor_date).dt.days.abs()

            # Step 1: try ±7 days
            mask_7 = date_diff <= 7
            if mask_7.sum() >= 1:
                prediction = float(df.loc[mask_7, "admissions"].mean())
            else:
                # Step 2: expand to ±14 days
                mask_14 = date_diff <= 14
                if mask_14.sum() >= 1:
                    prediction = float(df.loc[mask_14, "admissions"].mean())
                else:
                    # Step 3: fallback to parent's logic
                    if len(df) >= 53:
                        closest_idx = date_diff.idxmin()
                        closest_diff = int(date_diff.loc[closest_idx])

                        if closest_diff <= 14:
                            prediction = float(df.loc[closest_idx, "admissions"])
                        else:
                            before = df[df["date"] < anchor_date]
                            after = df[df["date"] > anchor_date]

                            if len(before) > 0 and len(after) > 0:
                                val_before = float(before.iloc[-1]["admissions"])
                                val_after = float(after.iloc[0]["admissions"])
                                prediction = (val_before + val_after) / 2.0
                            elif len(before) > 0:
                                prediction = float(before.iloc[-1]["admissions"])
                            elif len(after) > 0:
                                prediction = float(after.iloc[0]["admissions"])
                            else:
                                prediction = float(df["admissions"].mean())
                    else:
                        # Day-of-year matching with wrap-around for shorter history
                        target_doy = target_end_date.dayofyear
                        df_doy = df["date"].dt.dayofyear
                        doy_diff = (df_doy - target_doy).abs()
                        doy_diff_wrapped = np.minimum(doy_diff, 365 - doy_diff)

                        mask = doy_diff_wrapped <= 10
                        if mask.sum() > 0:
                            prediction = float(df.loc[mask, "admissions"].mean())
                        else:
                            prediction = float(df["admissions"].mean())
        else:
            # Fewer than 3 rows (shouldn't occur given data ranges)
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