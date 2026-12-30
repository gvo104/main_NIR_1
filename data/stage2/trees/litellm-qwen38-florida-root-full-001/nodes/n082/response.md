

```python
"""
Undamped short-horizon trend with seasonal anchor for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date and align all calculations to target_end_date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Find the seasonal anchor as the row closest to (target_end_date - 364 days);
     if the date gap exceeds 21 days, set anchor = None.
  4. For lag_days <= 28:
     a. n = min(6, len(df)); if n < 3, use fallback: last_obs if anchor is None,
        otherwise 0.8*last_obs + 0.2*anchor.
     b. Fit OLS on the last n admissions with x = 0..n-1.
     c. If Sxx == 0, SS_tot == 0, slope is nonfinite, or slope <= 0, or R2 < 0.3:
        use the same fallback.
     d. h = lag_days / 7.0. trend = intercept + slope * ((n-1) + h).
        NOTE: h is used directly (undamped), not a geometrically damped increment.
     e. forecast = 0.5*trend + 0.5*anchor when anchor exists, else trend.
  5. For lag_days > 28: forecast = 0.2*last_obs + 0.8*anchor, or last_obs if anchor is None.
  6. Clip to finite nonnegative and write ./working/prediction.json.

Deviation from parent (n040): The parent used a geometric damping factor phi=0.9 on the
extrapolation distance, giving damped_increment = phi*(1-phi^h)/(1-phi) instead of h.
The undamped ancestor n019 (MAE 345.53) outperformed the damped parent (MAE 355.24) by
~10 MAE points, indicating the recent trend is persistent enough that full extrapolation
is preferable. This version removes the damping entirely, using h directly.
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

    # Handle edge case: empty or single-row history
    if len(df) == 0:
        forecast = 0.0
    elif len(df) == 1:
        forecast = float(df.iloc[-1]["admissions"])
        if not np.isfinite(forecast) or forecast < 0:
            forecast = 0.0
    else:
        # Last observation
        last_obs = df.iloc[-1]
        last_obs_date = last_obs["date"]
        last_obs_val = float(last_obs["admissions"])

        # Compute lag_days
        lag_days = (target_end_date - last_obs_date).days

        # Find seasonal anchor = row closest to (target_end_date - 364 days)
        seasonal_target = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - seasonal_target).abs()
        idx = date_diffs.idxmin()
        seasonal_analogue_val = float(df.loc[idx, "admissions"])
        seasonal_gap = int(date_diffs.min().days)

        if seasonal_gap > 21:
            seasonal_analogue_val = None

        # Determine forecast based on lag
        if lag_days <= 28:
            # Short-lag: try undamped trend extrapolation
            n = min(6, len(df))

            if n < 3:
                # Fallback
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
                    # Degenerate case
                    if seasonal_analogue_val is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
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

                    if (not np.isfinite(slope)) or slope <= 0 or r_squared < 0.3:
                        # Fallback
                        if seasonal_analogue_val is None:
                            forecast = last_obs_val
                        else:
                            forecast = 0.8 * last_obs_val + 0.2 * seasonal_analogue_val
                    else:
                        # Undamped trend extrapolation: use h directly
                        h = lag_days / 7.0
                        trend = intercept + slope * ((n - 1) + h)

                        if seasonal_analogue_val is None:
                            forecast = trend
                        else:
                            forecast = 0.5 * trend + 0.5 * seasonal_analogue_val
        else:
            # Long-lag: 0.2*last_obs + 0.8*anchor
            if seasonal_analogue_val is None:
                forecast = last_obs_val
            else:
                forecast = 0.2 * last_obs_val + 0.8 * seasonal_analogue_val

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