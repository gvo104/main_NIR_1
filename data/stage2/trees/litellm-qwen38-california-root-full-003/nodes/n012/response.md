

```python
"""
Short-lag Linear Trend Extrapolation with Corrected Horizon and Seasonal Naive Fallback

Mechanism:
- When the target date is within 28 days of the last observation (short-lag),
  fit an OLS linear regression to the last 6 observations (minimum 3) and
  extrapolate to the correct future position matching target_end_date.
  Specifically, compute steps = max(1, target_lag_days // 7) and predict at
  x = n + (steps - 1), where n is the number of observations used. This ensures
  the linear trend is evaluated at the position corresponding to the actual
  target date rather than always one step beyond the last observation.
- When the target date is more than 28 days from the last observation
  (long-lag), fall back to seasonal naive: the value observed 52 weeks
  (364 days) before the target date, with ±14 day tolerance. If no row is
  within tolerance, use the mean of the nearest rows on either side. If
  history has fewer than 53 rows, use day-of-year matching with ±10 day
  wrap-around tolerance.
- If fewer than 3 rows available, use the mean of all rows.

Applicability:
- Short-lag origins benefit from trend extrapolation when the flu season
  is actively rising or declining. The corrected horizon ensures the
  prediction aligns with the actual target date, improving accuracy when
  the lag is 14 or 21 days (2 or 3 weeks beyond the last observation).
- Long-lag origins (where recent data is from a different season) use
  seasonal naive which relies on prior-year patterns.

Deviation from planner direction: None. The implementation follows the
direction exactly: steps = max(1, target_lag_days // 7), predict at
x = n + (steps - 1).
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
        # Long-lag or insufficient data: seasonal naive
        if len(df) >= 3:
            target_minus_52w = target_end_date - timedelta(days=364)

            if len(df) >= 53:
                # Main path: find the row closest to target_minus_52w
                date_diff_days = (df["date"] - target_minus_52w).dt.days.abs()
                closest_idx = date_diff_days.idxmin()
                closest_diff = int(date_diff_days.loc[closest_idx])

                if closest_diff <= 14:
                    prediction = float(df.loc[closest_idx, "admissions"])
                else:
                    # No row within ±14 days: use mean of nearest rows on either side
                    before = df[df["date"] < target_minus_52w]
                    after = df[df["date"] > target_minus_52w]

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
                # Fallback for shorter history: day-of-year matching with wrap-around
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