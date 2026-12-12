```python
#!/usr/bin/env python3
"""
Seasonal Naive with Lag-Adaptive Persistence Blend for weekly California influenza hospital admissions.

Mechanism:
1. Compute the seasonal target date as target_end_date minus 364 days (one calendar year, 52 weeks).
2. Find the closest historical observation to the seasonal target date.
   - If within 14 days, use that observation's value directly.
   - If within 21 days (but >14), use the median of all observations in that 21-day window.
   - If no observations within 21 days, use the median of all observations in the same
     calendar month as target_end_date from any year in history.
   - If still no rows, fall back to the last observed value.
3. Blend with the last observed value using a lag-adaptive weight:
   - lag_days <= 21: w_recent = 0.7
   - 21 < lag_days <= 60: w_recent = 0.3
   - lag_days > 60: w_recent = 0.0
4. forecast = w_recent * last_obs_value + (1 - w_recent) * seasonal_value
5. Clamp to nonnegative; if not finite, fall back to last_obs_value.

Applicability: Best for long-lag origins (161-203 days) where the same week last year
provides a direct and accurate predictor without unreliable trend extrapolation, and for
short-lag origins where blending captures both the seasonal baseline and any year-specific
deviation.

No material deviation from the planned mechanism.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    lag_days = (target_end_date - last_obs_date).days

    # Step 1: Compute seasonal target date (one year ago, 364 days = 52 weeks)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)

    # Step 2: Find closest observation to seasonal_target_date
    date_diffs = (df["date"] - seasonal_target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff_days = date_diffs.loc[min_diff_idx].days

    if min_diff_days <= 14:
        seasonal_value = float(df["admissions"].iloc[min_diff_idx])
    elif min_diff_days <= 21:
        # Take all rows within 21 days of seasonal_target_date
        mask = date_diffs <= pd.Timedelta(days=21)
        if mask.any():
            seasonal_value = float(df["admissions"].loc[mask].median())
        else:
            seasonal_value = last_obs_value
    else:
        # No rows within 21 days; use same calendar month as target_end_date
        target_month = target_end_date.month
        mask_month = (df["date"].dt.month == target_month)
        if mask_month.any():
            seasonal_value = float(df["admissions"].loc[mask_month].median())
        else:
            seasonal_value = last_obs_value

    # Step 3: Compute blend weight based on lag
    if lag_days <= 21:
        w_recent = 0.7
    elif lag_days <= 60:
        w_recent = 0.3
    else:
        w_recent = 0.0

    # Step 4: Forecast
    forecast = w_recent * last_obs_value + (1.0 - w_recent) * seasonal_value

    # Step 5: Clamp to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_obs_value)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```