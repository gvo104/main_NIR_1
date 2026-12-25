

```python
"""
R²-adaptive trend-persistence blend for short-lag, seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, len(df)) observations.
     - Assign x = week offset from last observation: x[i] = i - (n-1),
       so the last observation has x=0 and the oldest of the window has x=-(n-1).
     - Fit y = a + b*x via numpy.polyfit(x, y, 1).
     - Extrapolate to x_future = target_lag_days / 7.0 to get trend_pred.
     - Compute R² = 1 - SS_res/SS_tot of the fit (R²=0 if SS_tot==0).
     - Set w_trend = clip(0.3 + 0.4 * R², 0.3, 0.7), w_persist = 1 - w_trend.
     - forecast = w_trend * trend_pred + w_persist * last_obs.
     - Clip to max(0, forecast).
     - Fallback: if fewer than 3 observations, use last_obs directly.
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The fixed 0.5/0.5 blend over-weights the linear trend when it is noisy
  (low R²) and under-weights it when the trend is strong and consistent.
  Adapting the trend weight as w_trend = 0.3 + 0.4 * R² (clamped to [0.3, 0.7])
  reduces MAE by trusting the trend more when the fit is good and falling back
  toward persistence when it is not. Expected benefit is concentrated on
  short-lag origins where the 6-point window sometimes captures a turning
  point or noisy segment.

Deviation note:
  The parent used a fixed 0.5/0.5 blend. This implementation replaces that
  with an R²-adaptive weight. All other logic (long-lag seasonal mean,
  x-axis convention, clipping) is preserved from the parent.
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
            # Short-lag branch: R²-adaptive trend-persistence blend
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

                # Compute R² of the fit
                y_hat = a + b * x
                y_mean = np.mean(y)
                ss_tot = np.sum((y - y_mean) ** 2)
                ss_res = np.sum((y - y_hat) ** 2)

                if ss_tot == 0:
                    r_squared = 0.0
                else:
                    r_squared = 1.0 - ss_res / ss_tot

                # Adaptive weight: w_trend = clip(0.3 + 0.4 * R², 0.3, 0.7)
                w_trend = np.clip(0.3 + 0.4 * r_squared, 0.3, 0.7)
                w_persist = 1.0 - w_trend

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Adaptive blend
                forecast = w_trend * trend_pred + w_persist * last_obs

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