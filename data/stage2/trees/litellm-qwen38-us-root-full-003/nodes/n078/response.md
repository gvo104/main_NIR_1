

```python
"""
Trend-persistence-seasonal three-way blend for short-lag, seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, len(df)) observations.
     - Assign x = week offset from last observation: x[i] = i - (n-1),
       so the last observation has x=0 and the oldest of the window has x=-(n-1).
     - Fit y = a + b*x via numpy.polyfit(x, y, 1).
     - Extrapolate to x_future = target_lag_days / 7.0 to get trend_pred.
     - Find seasonal_anchor: anchor_ts = target_end_date - 364 days;
       find the observation in history closest to anchor_ts; if within 7 days,
       use its admissions value as seasonal_anchor; if no observation within 7 days,
       set seasonal_anchor = None.
     - If seasonal_anchor is not None:
         forecast = (trend_pred + last_obs + seasonal_anchor) / 3.0
     - If seasonal_anchor is None (fallback):
         forecast = 0.5 * trend_pred + 0.5 * last_obs
     - Clip to max(0, forecast).
     - Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The parent's R²-adaptive blend of trend and persistence can under-predict
  during rapid seasonal onset (e.g., fall acceleration) because the 6-week
  linear trend captures an accelerating arc that extrapolates below the
  seasonal level. Adding the same-week-last-year value as a third equal-weight
  component anchors the forecast to the seasonal level, preventing
  under-prediction. Expected to reduce MAE on short-lag origins where the
  seasonal anchor is available and the trend alone would under-shoot.

Deviation note:
  The parent used an R²-adaptive two-way blend (trend + persistence). This
  implementation replaces that with a three-way equal-weight blend
  (trend + persistence + seasonal anchor) when the seasonal anchor is
  available, and falls back to a 0.5/0.5 blend when it is not. All other
  logic (long-lag seasonal mean, x-axis convention, clipping) is preserved.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        target_lag_days = (target_end_date - last_obs_date).days

        if target_lag_days <= 21:
            # Short-lag branch: trend-persistence-seasonal three-way blend
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation directly
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # x[i] = i - (n_points - 1), so last obs has x=0
                x = np.arange(n_points, dtype=float) - (n_points - 1)
                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x_future = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                trend_pred = a + b * x_future

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Find seasonal anchor: target_end_date - 364 days
                anchor_ts = pd.Timestamp(target_end_date - timedelta(days=364))
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 7:
                    seasonal_anchor = float(df["admissions"].iloc[closest_idx])
                    # Three-way equal-weight blend
                    forecast = (trend_pred + last_obs + seasonal_anchor) / 3.0
                else:
                    # Fallback: no seasonal anchor available, use 0.5/0.5 blend
                    forecast = 0.5 * trend_pred + 0.5 * last_obs

                forecast = max(0.0, float(forecast))
        else:
            # Long-lag branch: multi-year seasonal mean
            first_date = df["date"].iloc[0]

            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                # Stop when anchor is before the first available observation
                if anchor_ts < first_date:
                    break

                # Find the observation closest to the anchor
                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

            # Determine forecast based on number of matches
            if len(matches) >= 2:
                forecast = float(np.mean(matches))
            elif len(matches) == 1:
                forecast = float(matches[0])
            else:
                forecast = float(df["admissions"].median())

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```