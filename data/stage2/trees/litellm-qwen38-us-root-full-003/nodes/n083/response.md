

```python
"""
Single-observation ratio numerator for short-lag seasonal forecasting.

Mechanism:
  1. Read task.json and history.csv.
  2. Compute target_lag_days = (target_end_date - last_obs_date).days.
  3. Short-lag branch (target_lag_days <= 21):
     a) Set ratio_num = last_obs (the single last observation, no smoothing).
     b) Compute seasonal_mean_last: for k=1,2,..., anchor = last_obs_date - 364*k days;
        collect admissions within 4 days of each anchor; average them.
     c) Compute seasonal_mean_target: same procedure anchored at target_end_date.
     d) If both seasonal means are valid (>0):
        ratio = ratio_num / seasonal_mean_last; forecast = ratio * seasonal_mean_target.
     e) Fallback: if seasonal_mean_last is None or 0, or seasonal_mean_target is None or 0,
        use ratio_num as the forecast.
     f) Clip to max(0, forecast).
  4. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date.
     - Fallback: 1 match use it; 0 matches use median of history.
  5. Ensure forecast is finite and nonnegative.

Rationale:
  The parent used a 0.6/0.4 weighted average of the last two observations as the
  ratio numerator, which introduced lag and degraded accuracy. Reverting to the
  single last observation recovers the responsiveness to the current epidemic
  state, which is the dominant signal for a 2-week-ahead forecast.

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516
  ratio_num = 2516
  seasonal_mean_last: anchor 2023-11-10 -> match 2023-11-11 (2776)
  seasonal_mean_target: anchor 2023-11-24 -> match 2023-11-25 (4387)
  ratio = 2516/2776 ≈ 0.9063; forecast = 0.9063 * 4387 ≈ 3976
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_seasonal_mean(df, anchor_date, first_date):
    """
    Compute mean of observations within 4 days of (anchor_date - 364*k) for k=1,2,...
    Returns None if no matches found.
    """
    matches = []
    k = 1
    while True:
        anchor = anchor_date - timedelta(days=364 * k)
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

    if len(matches) == 0:
        return None
    return float(np.mean(matches))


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
        last_obs = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_obs_date).days
        first_date = df["date"].iloc[0]

        if target_lag_days <= 21:
            # Short-lag branch: seasonal ratio scaling with single last observation
            ratio_num = last_obs

            seasonal_mean_last = compute_seasonal_mean(df, last_obs_date, first_date)
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )

            if (
                seasonal_mean_last is not None
                and seasonal_mean_last > 0
                and seasonal_mean_target is not None
                and seasonal_mean_target > 0
            ):
                ratio = ratio_num / seasonal_mean_last
                forecast = ratio * seasonal_mean_target
            else:
                # Fallback: use ratio_num as the forecast
                forecast = ratio_num

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: multi-year seasonal mean
            matches = []
            k = 1
            while True:
                anchor = target_end_date - timedelta(days=364 * k)
                anchor_ts = pd.Timestamp(anchor)

                if anchor_ts < first_date:
                    break

                diffs = (df["date"] - anchor_ts).abs()
                closest_idx = diffs.idxmin()
                diff_days = diffs.iloc[closest_idx].days

                if diff_days <= 4:
                    matches.append(float(df["admissions"].iloc[closest_idx]))

                k += 1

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