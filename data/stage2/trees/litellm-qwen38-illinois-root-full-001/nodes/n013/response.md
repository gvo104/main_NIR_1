

```python
#!/usr/bin/env python3
"""
Seasonal-Anchored Trend for one-week-ahead forecasting of weekly Illinois
influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2 (short-lag):
  (1) Compute trend: take last 6 observations, fit linear regression
      (numpy polyfit degree 1) with x = week index (0-based), y = admissions.
      Extrapolate to x = (target_end_date - first_date_in_window).days / 7.
      Clamp to max(0, result).
  (2) Find the observation in history closest to (target_end_date - 364 days)
      within ±14 day tolerance. If found, set seasonal = that observation's
      admissions value. If not found, set seasonal = None.
  (3) If seasonal is not None: final = 0.6 * trend + 0.4 * seasonal,
      clamped to max(0, result). If seasonal is None: final = trend.
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28 (long-lag): keep parent's annual analogue logic unchanged
  (±7 day, then ±14 day, then same-month prior-year median, then overall median).
- Fallback: if polyfit fails (e.g., all y values identical), use persistence
  (last observed value).

The seasonal analogue encodes the expected seasonal level from the prior year,
which a pure linear trend may underestimate when the flu season is ramping up
along a trajectory similar to the prior year. Blending 0.6 trend + 0.4 seasonal
captures both the recent momentum and the seasonal context.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28 and len(df) >= 2:
            # Short-lag: trend + seasonal blend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]
            x = np.arange(n, dtype=float)

            # Fit linear regression
            try:
                coeffs = np.polyfit(x, y, 1)
                slope, intercept = coeffs
                x_target = (target_end_date - first_date).days / 7.0
                trend = slope * x_target + intercept
                trend = max(0.0, float(trend))
            except Exception:
                # Fallback: persistence (last observed value)
                trend = max(0.0, float(df.iloc[-1]["admissions"]))

            # Find seasonal analogue: observation closest to target_end_date - 364 days
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=14)

            if mask.any():
                candidates = df[mask]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                seasonal = float(df.loc[closest_idx, "admissions"])
                forecast = 0.6 * trend + 0.4 * seasonal
            else:
                # No seasonal analogue found, fall back to pure trend
                forecast = trend

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic (parent's approach)
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            forecast = None

            # Try ±7 days first
            mask_7 = date_diffs <= pd.Timedelta(days=7)
            if mask_7.any():
                candidates = df[mask_7]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])
            else:
                # Try ±14 days
                mask_14 = date_diffs <= pd.Timedelta(days=14)
                if mask_14.any():
                    candidates = df[mask_14]
                    closest_idx = (candidates["date"] - anchor).abs().idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])
                else:
                    # Fallback: median of observations in the same month of the prior year
                    target_month = target_end_date.month
                    prior_year = target_end_date.year - 1

                    month_mask = (df["date"].dt.month == target_month) & (
                        df["date"].dt.year == prior_year
                    )
                    if month_mask.any():
                        forecast = float(df.loc[month_mask, "admissions"].median())
                    else:
                        # Last resort: overall median
                        forecast = (
                            float(df["admissions"].median()) if len(df) > 0 else 0.0
                        )

            forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```