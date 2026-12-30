

```python
#!/usr/bin/env python3
"""
Adaptive seasonal weight by proximity for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute lag_days = (target_end_date - last_observation_date).days
- If lag_days <= 28 and len(df) >= 2:
  (1) Compute trend_persistence: take last 6 observations, fit linear regression
      (numpy polyfit degree 1) with x = week index (0-based), y = admissions.
      Extrapolate to x = (target_end_date - first_date_in_window).days / 7.
      Clamp to max(0, result). Then trend_persistence = 0.5*trend + 0.5*last.
  (2) Find seasonal_ref: closest observation to target_end_date - 364 days
      within 14 days tolerance.
  (3) If seasonal_ref found and > 0: compute r = trend_persistence / seasonal_ref.
      Set adaptive weight w based on r:
        - 0.7 <= r <= 1.3: w = 0.5 (seasonal confirms the level)
        - 0.4 <= r < 0.7: w = 0.3 (moderate divergence)
        - r < 0.4: w = 0.15 (early onset, seasonal likely ahead of current phase)
        - 1.3 < r <= 2.0: w = 0.3 (current trajectory above seasonal)
        - r > 2.0: w = 0.15 (current far exceeds seasonal, trust trend more)
      forecast = (1-w) * trend_persistence + w * seasonal_ref
  (4) If seasonal_ref not found or <= 0: forecast = trend_persistence.
  (5) Clamp to max(0, forecast).
- If lag_days <= 28 and len(df) == 1: use the single value.
- If lag_days > 28: annual analogue logic (closest to target_end_date - 364
  with ±7 then ±14 tolerance, then same-month prior-year median, then overall median).
- Fallback: if any step produces NaN or the window is empty, use 0.0.

This adaptive weighting reduces systematic bias: when the current trajectory
is far below the seasonal reference (early onset), the seasonal carries less
weight to avoid over-anchoring upward; when they are close, the seasonal
confirms the expected level and carries more weight.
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
            # Short-lag: adaptive seasonal weight blend
            n = min(6, len(df))
            window = df.iloc[-n:].reset_index(drop=True)

            y = window["admissions"].values.astype(float)
            first_date = window.iloc[0]["date"]

            # x = week index (0-based from oldest in window)
            x = np.arange(n, dtype=float)

            # Fit linear regression
            coeffs = np.polyfit(x, y, 1)
            slope, intercept = coeffs

            # Extrapolate to target_end_date
            x_target = (target_end_date - first_date).days / 7.0
            trend_forecast = slope * x_target + intercept
            trend_forecast = max(0.0, float(trend_forecast))

            # Persistence
            persistence = float(df.iloc[-1]["admissions"])

            # Trend-persistence blend
            trend_persistence = 0.5 * trend_forecast + 0.5 * persistence

            # Find seasonal reference: closest observation to target_end_date - 364
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - anchor).abs()

            seasonal_value = None
            mask_14 = date_diffs <= pd.Timedelta(days=14)
            if mask_14.any():
                candidates = df[mask_14]
                closest_idx = (candidates["date"] - anchor).abs().idxmin()
                seasonal_value = float(df.loc[closest_idx, "admissions"])

            # Adaptive weight based on proximity ratio
            if seasonal_value is not None and seasonal_value > 0:
                r = trend_persistence / seasonal_value
                if 0.7 <= r <= 1.3:
                    w = 0.5
                elif 0.4 <= r < 0.7:
                    w = 0.3
                elif r < 0.4:
                    w = 0.15
                elif 1.3 < r <= 2.0:
                    w = 0.3
                else:  # r > 2.0
                    w = 0.15
                forecast = (1.0 - w) * trend_persistence + w * seasonal_value
            else:
                forecast = trend_persistence

            forecast = max(0.0, float(forecast))

        elif lag_days <= 28 and len(df) == 1:
            # Only one observation, use it
            forecast = max(0.0, float(df.iloc[-1]["admissions"]))

        else:
            # Long-lag: annual analogue logic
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

    # Ensure forecast is finite and nonnegative
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```