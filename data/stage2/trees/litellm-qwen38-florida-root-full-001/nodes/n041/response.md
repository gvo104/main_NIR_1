

```python
"""
Shrunk year-over-year scaling for long-lag anchor in weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. For short-lag (lag_days <= 28): retain the parent's trend-extrapolated persistence logic.
     - Fit OLS on last min(6, n) observations.
     - If R² >= 0.3 and slope > 0, blend 50/50 with seasonal analogue.
     - Otherwise fall back to 0.8*last_obs + 0.2*seasonal_analogue.
  4. For long-lag (lag_days > 28): apply shrunk year-over-year scaling.
     - Find target anchor a = row closest to (target_end_date - 364 days).
       If gap > 21 days, a = None.
     - Find s = row closest to (last_obs_date - 364 days).
       If gap > 21 days or s <= 0, set ratio = 1.
     - Otherwise ratio = last_obs_val / s, clipped to [0.5, 2.0].
     - shrunk = 1 + (ratio - 1) / 3.0
     - If a is None: forecast = last_obs_val.
     - Else: forecast = 0.2 * last_obs_val + 0.8 * (shrunk * a).
  5. Clip final forecast to finite nonnegative. Write ./working/prediction.json.

Applicability: All 35 rolling forecast origins. The shrunk YoY scaling is only active
for long-lag origins (lag_days > 28) where same-calendar anchors are available.

Deviation from parent: The parent used a fixed 0.2/0.8 blend of last_obs and seasonal
analogue for long-lag origins. This direction adds a data-driven scaling factor derived
from the ratio of the current observation to its same-calendar-date prior-year value,
shrunk toward 1 by a factor of 1/3, and applied multiplicatively to the seasonal anchor.
This captures season intensity changes that the fixed blend discards.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Handle edge case: empty history
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Handle edge case: single row
    if len(df) == 1:
        forecast = float(df.iloc[-1]["admissions"])
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Last observation
    last_obs = df.iloc[-1]
    last_obs_date = last_obs["date"]
    last_obs_val = float(last_obs["admissions"])

    # Compute lag_days
    lag_days = (target_end_date - last_obs_date).days

    # Find seasonal_analogue = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    seasonal_analogue_val = float(df.loc[idx, "admissions"])
    seasonal_gap = int(date_diffs.min().days)

    if seasonal_gap > 21:
        seasonal_analogue_val = None

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: trend extrapolation (parent logic)
        n = min(6, len(df))

        if n < 3:
            # Fallback to parent blend
            if seasonal_analogue_val is None:
                forecast = last_obs_val
            else:
                forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
        else:
            # Fit OLS linear regression
            x = np.arange(n, dtype=float)
            y = df["admissions"].iloc[-n:].values.astype(float)

            x_mean = x.mean()
            y_mean = y.mean()
            Sxx = np.sum((x - x_mean) ** 2)
            Sxy = np.sum((x - x_mean) * (y - y_mean))

            if Sxx == 0:
                forecast = last_obs_val
            else:
                slope = Sxy / Sxx
                intercept = y_mean - slope * x_mean

                # Compute R²
                y_pred = intercept + slope * x
                SS_res = np.sum((y - y_pred) ** 2)
                SS_tot = np.sum((y - y_mean) ** 2)

                if SS_tot == 0:
                    r_squared = 0.0
                else:
                    r_squared = 1.0 - SS_res / SS_tot

                if r_squared < 0.3 or slope < 0:
                    # Fallback to parent blend
                    if seasonal_analogue_val is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
                else:
                    # Trend extrapolation
                    x_target = (n - 1) + lag_days / 7.0
                    trend_forecast = intercept + slope * x_target

                    if seasonal_analogue_val is None:
                        forecast = trend_forecast
                    else:
                        forecast = 0.5 * trend_forecast + 0.5 * seasonal_analogue_val
    else:
        # Long-lag: shrunk year-over-year scaling
        # Find target anchor a = row closest to (target_end_date - 364 days)
        # (This is the same as seasonal_analogue_val computed above)
        if seasonal_analogue_val is None:
            # Missing target anchor: fall back to last_obs
            forecast = last_obs_val
        else:
            a = seasonal_analogue_val

            # Find s = row closest to (last_obs_date - 364 days)
            s_target = last_obs_date - pd.Timedelta(days=364)
            s_date_diffs = (df["date"] - s_target).abs()
            s_idx = s_date_diffs.idxmin()
            s_val = float(df.loc[s_idx, "admissions"])
            s_gap = int(s_date_diffs.min().days)

            if s_gap > 21 or s_val <= 0:
                ratio = 1.0
            else:
                ratio = last_obs_val / s_val
                if not np.isfinite(ratio):
                    ratio = 1.0
                else:
                    ratio = np.clip(ratio, 0.5, 2.0)

            # Shrunk ratio
            shrunk = 1.0 + (ratio - 1.0) / 3.0

            # Final forecast
            forecast = 0.2 * last_obs_val + 0.8 * (shrunk * a)

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```