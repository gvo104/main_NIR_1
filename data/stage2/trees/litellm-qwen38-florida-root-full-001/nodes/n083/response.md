

```python
"""
Intensity-ratio-scaled seasonal anchor for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date; align to target_end_date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Find seasonal_anchor: row closest to (target_end_date - 364 days); gap <= 21 days, else None.
  4. Compute intensity ratio:
     a. current_mean = mean of last 4 admissions (or all if len < 4).
     b. ly_mean = mean of all rows with |date - (target_end_date - 364 days)| <= 21 days.
     c. If ly_mean > 0 and finite: ratio = current_mean / ly_mean, clipped to [0.3, 3.0].
        adjusted_anchor = anchor * ratio.
     d. Else: adjusted_anchor = anchor (fallback).
  5. For lag_days <= 28:
     a. n = min(6, len(df)); if n < 3, forecast = last_obs if no anchor
        else 0.8*last_obs + 0.2*adjusted_anchor.
     b. Fit OLS on last n; if slope > 0 and R2 >= 0.3:
        h = lag_days/7.0; trend = intercept + slope*((n-1)+h);
        forecast = 0.5*trend + 0.5*adjusted_anchor (or trend if no anchor).
     c. Else fallback: 0.8*last_obs + 0.2*adjusted_anchor (or last_obs).
  6. For lag_days > 28: forecast = 0.2*last_obs + 0.8*adjusted_anchor (or last_obs).
  7. Clip to finite nonnegative; write prediction.json.
  Fallback: if len(df)==0, forecast=0.0.

Deviation from parent: The parent used a raw seasonal anchor blended with a damped trend.
This version scales the anchor by an intensity ratio (current 4-week mean / last year's
same-calendar 4-week mean), correcting for year-to-year intensity differences. This reduces
over-prediction when the current season is weaker than last year's, which is common in
short-lag cases where recent admissions are far below last year's same calendar period.
The trend extrapolation is undamped (per the direction's instructions) rather than using
the parent's geometric damping, since the anchor scaling already addresses the main
source of bias.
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
        last_obs_date = df.iloc[-1]["date"]
        last_obs_val = float(df.iloc[-1]["admissions"])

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

        # Compute intensity ratio to scale the anchor
        adjusted_anchor = seasonal_analogue_val
        if seasonal_analogue_val is not None:
            # current_mean = mean of last 4 admissions (or all if fewer)
            n_cur = min(4, len(df))
            current_mean = float(df["admissions"].iloc[-n_cur:].mean())

            # ly_mean = mean of all rows within 21 days of seasonal_target
            ly_mask = (df["date"] - seasonal_target).abs() <= pd.Timedelta(days=21)
            ly_rows = df[ly_mask]

            if len(ly_rows) > 0:
                ly_mean = float(ly_rows["admissions"].mean())
                if ly_mean > 0 and np.isfinite(ly_mean):
                    ratio = current_mean / ly_mean
                    ratio = float(np.clip(ratio, 0.3, 3.0))
                    adjusted_anchor = seasonal_analogue_val * ratio
                # else: keep adjusted_anchor = seasonal_analogue_val (fallback)
            # else: keep adjusted_anchor = seasonal_analogue_val (fallback)

        # Determine forecast based on lag
        if lag_days <= 28:
            n = min(6, len(df))

            if n < 3:
                # Fallback for very short history
                if adjusted_anchor is None:
                    forecast = last_obs_val
                else:
                    forecast = 0.8 * last_obs_val + 0.2 * adjusted_anchor
            else:
                # Fit OLS linear regression on last n observations
                x = np.arange(n, dtype=float)
                y = df["admissions"].iloc[-n:].values.astype(float)

                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (y - y_mean))

                if Sxx == 0:
                    # Degenerate case
                    if adjusted_anchor is None:
                        forecast = last_obs_val
                    else:
                        forecast = 0.8 * last_obs_val + 0.2 * adjusted_anchor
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
                        # Fallback: blend last observation with adjusted anchor
                        if adjusted_anchor is None:
                            forecast = last_obs_val
                        else:
                            forecast = 0.8 * last_obs_val + 0.2 * adjusted_anchor
                    else:
                        # Trend extrapolation
                        h = lag_days / 7.0
                        trend = intercept + slope * ((n - 1) + h)

                        if adjusted_anchor is None:
                            forecast = trend
                        else:
                            forecast = 0.5 * trend + 0.5 * adjusted_anchor
        else:
            # Long-lag: weight toward seasonal anchor
            if adjusted_anchor is None:
                forecast = last_obs_val
            else:
                forecast = 0.2 * last_obs_val + 0.8 * adjusted_anchor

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