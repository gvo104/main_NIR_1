

```python
"""
Trend-persistence without seasonal anchor for short-lag origins.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. Take the last min(6, len(df)) observations.
     b. If fewer than 3 observations, use last_obs directly.
     c. Fit y = a + b*x via np.polyfit where x[i] = i - (n-1)
        (last obs has x=0, oldest in window has x=-(n-1)).
     d. Extrapolate to x_future = target_lag_days / 7.0 to get trend_pred.
     e. If trend_pred < 0, clip to 0 before blending.
     f. forecast = 0.5 * trend_pred + 0.5 * last_obs.
     g. Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean: anchor at target_end_date - 364*k for k=1,2,...
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The 0.6 weight on the prior-year same-week value in the parent (n039)
  biased forecasts toward last year's absolute level, which is harmful when
  this year's season differs in timing or magnitude. Removing the seasonal
  anchor and reverting to the pure trend-persistence blend (0.5 trend + 0.5
  last observation) should recover the n018-level MAE (~5950) from the
  parent's 6098.

  For long-lag origins (>21 days), recent observations are too stale, so the
  multi-year seasonal mean is retained as a robust fallback.

Deviation note:
  No deviation from the implementation instructions. The seasonal anchor
  lookup and blending step are entirely removed from the short-lag branch.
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
            # Short-lag branch: trend-persistence blend (no seasonal anchor)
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

                # Clip trend_pred to 0 if negative before blending
                if trend_pred < 0:
                    trend_pred = 0.0

                # Last observed value
                last_obs = float(recent["admissions"].iloc[-1])

                # Pure trend-persistence blend (no seasonal anchor)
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