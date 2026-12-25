

```python
"""
Long-lag seasonal ratio scaling for weekly US influenza hospital admissions.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Ratio trend extrapolation over the last up to 4 weeks, same as parent.
     - Fit linear regression on ratios (obs / seasonal_mean) for available weeks,
       extrapolate one step forward, multiply by target seasonal mean.
     - Fallback: single-ratio method, then last_obs.
  3. Long-lag branch (target_lag_days > 21):
     a. Compute seasonal_mean_target = compute_seasonal_mean(df, target_end_date, first_date).
     b. Compute seasonal_mean_last = compute_seasonal_mean(df, last_obs_date, first_date).
     c. If both are not None and > 0:
          ratio = last_obs / seasonal_mean_last
          forecast = ratio * seasonal_mean_target
     d. If seasonal_mean_last is None or <= 0:
          forecast = seasonal_mean_target (raw seasonal mean, parent behavior)
     e. If seasonal_mean_target is None or <= 0:
          forecast = median of df['admissions']
     f. Clip to max(0, forecast), ensure finite.

Rationale:
  In long-lag scenarios (e.g., 161-203 day lag), the last observation may be
  from a very different epidemic phase than the target week. The ratio of the
  last observation to its own seasonal mean captures the year-specific epidemic
  intensity. Applying this ratio to the target week's seasonal mean scales the
  long-lag forecast to reflect whether the current season is running above or
  below historical norms.

Control trace (target_lag_days=203, long-lag branch):
  last_obs_date=2024-04-27, last_obs=2337, target_end_date=2024-11-16
  seasonal_mean_target: anchor 2023-11-18 -> 3422 (one match) => 3422
  seasonal_mean_last: anchor 2023-04-29 -> 909 (one match) => 909
  ratio = 2337/909 ≈ 2.571
  forecast = 2.571 * 3422 ≈ 8798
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
            # Short-lag branch: ratio trend extrapolation
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )

            if seasonal_mean_target is not None and seasonal_mean_target > 0:
                # Compute ratios for the last up to 4 weeks
                ratios = []
                for t in range(4):
                    obs_date = last_obs_date - timedelta(days=7 * t)
                    obs_ts = pd.Timestamp(obs_date)

                    # Find observation closest to obs_date
                    diffs = (df["date"] - obs_ts).abs()
                    closest_idx = diffs.idxmin()
                    diff_days = diffs.iloc[closest_idx].days

                    if diff_days > 4:
                        continue

                    obs_val = float(df["admissions"].iloc[closest_idx])

                    # Compute seasonal mean for this date
                    sm = compute_seasonal_mean(df, obs_date, first_date)

                    if sm is not None and sm > 0:
                        ratio = obs_val / sm
                        ratios.append(ratio)

                # ratios is ordered from newest (t=0) to oldest (t=3)
                # Reverse to get oldest to newest for time indices 0, 1, ..., n-1
                ratios = ratios[::-1]
                n = len(ratios)

                if n >= 2:
                    # Fit linear trend and extrapolate one step forward
                    x = np.arange(n, dtype=float)
                    coeffs = np.polyfit(x, np.array(ratios, dtype=float), 1)
                    extrapolated_ratio = float(np.polyval(coeffs, n))
                    forecast = extrapolated_ratio * seasonal_mean_target
                else:
                    # Fall back to single-ratio method
                    seasonal_mean_last = compute_seasonal_mean(
                        df, last_obs_date, first_date
                    )
                    if seasonal_mean_last is not None and seasonal_mean_last > 0:
                        ratio = last_obs / seasonal_mean_last
                        forecast = ratio * seasonal_mean_target
                    else:
                        forecast = last_obs
            else:
                # seasonal_mean_target is None or 0, fall back to last_obs
                forecast = last_obs

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: seasonal ratio scaling
            seasonal_mean_target = compute_seasonal_mean(
                df, target_end_date, first_date
            )
            seasonal_mean_last = compute_seasonal_mean(
                df, last_obs_date, first_date
            )

            if seasonal_mean_target is not None and seasonal_mean_target > 0:
                if seasonal_mean_last is not None and seasonal_mean_last > 0:
                    ratio = last_obs / seasonal_mean_last
                    forecast = ratio * seasonal_mean_target
                else:
                    # seasonal_mean_last unavailable, use raw seasonal mean
                    forecast = seasonal_mean_target
            else:
                # seasonal_mean_target unavailable, use median
                forecast = float(df["admissions"].median())

            forecast = max(0.0, forecast)

    # Ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```