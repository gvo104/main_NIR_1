

```python
#!/usr/bin/env python3
"""
Trend-Weighted Short-Lag Forecast for weekly US influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_obs_date).days
- Compute target_last_year = target_end_date - 364 days
- Find all rows with |date - target_last_year| <= 14 days for seasonal analogue
- Short-lag (gap_days <= 28):
  1. Take last min(6, n) rows and fit OLS linear regression of admissions on week-index (0-based from oldest)
  2. Compute gap_weeks = gap_days / 7
  3. trend_forecast = last_obs + slope * gap_weeks
  4. If has_analogue: prediction = 0.5 * max(trend_forecast, 0) + 0.5 * seasonal_analogue
  5. Else: prediction = max(trend_forecast, 0)
  6. Clip to [0, infinity)
- Long-lag (gap > 28): keep parent logic (seasonal_analogue or 0.0)
- Fallback: if n < 2, use last_obs directly. If slope is non-finite, fall back to last_obs for trend component.

Applicability: In the short-lag regime, a strong directional trend (e.g., rapid seasonal rise)
makes the last observation a poor proxy for the target-week value. Replacing the last-observation
component with a linear trend extrapolation to the target date captures momentum and should reduce
MAE on origins where the seasonal trajectory is steep.

Deviation from parent: The parent's short-lag branch uses 0.5 * last_obs + 0.5 * seasonal_analogue.
This version replaces last_obs with a linear trend extrapolation (last_obs + slope * gap_weeks)
fitted on the last up-to-6 weeks, capturing the direction and speed of the recent trend.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_obs_admissions = float(history["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        # Compute target last year date (364 days = 52 weeks, preserves day-of-week)
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find all rows within 14 days of target_last_year
        diffs = (history["date"] - target_last_year).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidate_indices = history.index[mask]

        if len(candidate_indices) >= 1:
            seasonal_analogue = float(
                history.loc[candidate_indices, "admissions"].mean()
            )
            has_analogue = True
        else:
            has_analogue = False

        if gap_days <= 28:
            # Short-lag branch: trend-weighted forecast
            if n < 2:
                # Fallback: not enough data for trend, use last observation
                trend_forecast = last_obs_admissions
            else:
                # Take last min(6, n) rows
                k = min(6, n)
                recent = history.iloc[-k:]
                x = np.arange(k, dtype=np.float64)
                y = recent["admissions"].values.astype(np.float64)

                # OLS linear regression: y = intercept + slope * x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)

                if ss_xx == 0 or not np.isfinite(ss_xx):
                    slope = 0.0
                else:
                    ss_xy = np.sum((x - x_mean) * (y - y_mean))
                    slope = ss_xy / ss_xx

                if not np.isfinite(slope):
                    slope = 0.0

                gap_weeks = gap_days / 7.0
                trend_forecast = last_obs_admissions + slope * gap_weeks

            if has_analogue:
                prediction = 0.5 * max(trend_forecast, 0.0) + 0.5 * seasonal_analogue
            else:
                prediction = max(trend_forecast, 0.0)
        else:
            # Long-lag branch: pure seasonal analogue (parent logic unchanged)
            if has_analogue:
                prediction = seasonal_analogue
            else:
                prediction = 0.0

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```