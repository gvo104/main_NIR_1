

```python
"""
Short-lag Holt trend with seasonal anchor for weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json; sort by date.
  2. Compute lag_days = (target_end_date - last_obs_date).days.
  3. Find seasonal anchor = row closest to (target_end_date - 364 days) within 21 days.
  4. For short-lag (lag_days <= 28):
     - Apply Holt exponential smoothing (alpha=0.4, beta=0.2) on last m=min(12,n) rows.
     - Initialize level to first value, trend to second minus first (0 if m<2).
     - h = max(0, round(lag_days/7)); trend_forecast = level + h*trend.
     - If anchor is None: forecast = trend_forecast.
     - Else: forecast = 0.5*trend_forecast + 0.5*anchor.
     - Fallback: with fewer than 3 rows, use 0.8*last_obs + 0.2*anchor (or last_obs if no anchor).
  5. For long-lag (lag_days > 28): retain parent's shrunk YoY scaling.
  6. Clip final forecast to finite nonnegative. Write ./working/prediction.json.

Applicability: All 35 rolling forecast origins.

Deviation from parent: The parent used OLS linear regression on last 6 rows for short-lag.
This replaces it with Holt exponential smoothing on last 12 rows, which weights recent
observations more heavily and better captures sharp recent increases in admissions.
The 50/50 blend with the prior-year seasonal anchor preserves stability on flat weeks.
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

    # Find seasonal anchor = row closest to (target_end_date - 364 days)
    seasonal_target = target_end_date - pd.Timedelta(days=364)
    date_diffs = (df["date"] - seasonal_target).abs()
    idx = date_diffs.idxmin()
    anchor = float(df.loc[idx, "admissions"])
    anchor_gap = int(date_diffs.min().days)

    if anchor_gap > 21:
        anchor = None

    # Determine forecast based on lag
    if lag_days <= 28:
        # Short-lag: Holt exponential smoothing
        n = len(df)
        m = min(12, n)

        if m < 3:
            # Fallback: fewer than 3 rows
            if anchor is None:
                forecast = last_obs_val
            else:
                forecast = 0.8 * last_obs_val + 0.2 * anchor
        else:
            # Holt exponential smoothing on last m rows
            y = df["admissions"].iloc[-m:].values.astype(float)

            alpha = 0.4
            beta = 0.2

            # Initialize
            level = y[0]
            trend = y[1] - y[0] if m >= 2 else 0.0

            # Update for each subsequent row
            for i in range(2, m):
                old_level = level
                level = alpha * y[i] + (1.0 - alpha) * (level + trend)
                trend = beta * (level - old_level) + (1.0 - beta) * trend

            # Forecast horizon in weeks
            h = max(0, round(lag_days / 7))

            if h == 0:
                trend_forecast = level
            else:
                trend_forecast = level + h * trend

            # Check for nonfinite or negative
            if not np.isfinite(trend_forecast) or trend_forecast < 0:
                if not np.isfinite(level):
                    trend_forecast = last_obs_val
                else:
                    trend_forecast = max(0.0, level)

            if anchor is None:
                forecast = trend_forecast
            else:
                forecast = 0.5 * trend_forecast + 0.5 * anchor
    else:
        # Long-lag: shrunk year-over-year scaling (parent logic)
        if anchor is None:
            forecast = last_obs_val
        else:
            a = anchor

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