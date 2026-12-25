

```python
"""
Ratio trend extrapolation for short-lag, with seasonal mean for long-lag.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. For each of the last up to 4 weeks (t = 0, 1, 2, 3 from last_obs_date),
        compute ratio_t = obs_t / seasonal_mean_t using the same
        compute_seasonal_mean function (multi-year same-calendar-week mean).
        Collect only weeks where the observation exists (within 4 days) and
        seasonal_mean_t is not None and > 0.
     b. If at least 2 valid ratios exist, assign time indices 0, 1, ..., n-1
        (oldest to newest) and fit a linear regression (np.polyfit degree 1).
        Extrapolate to time index n (one step beyond the last observed ratio).
        forecast = extrapolated_ratio * seasonal_mean_target.
     c. If fewer than 2 valid ratios, fall back to the parent's single-ratio
        method (last_obs / seasonal_mean_last * seasonal_mean_target).
     d. If seasonal_mean_target is None or 0, fall back to last_obs.
     e. Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date (unchanged from parent).
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  The ratio of each observation to its same-calendar-week historical mean
  captures the epidemic's relative intensity. During growth or decline, this
  ratio follows a trend. Extrapolating the ratio trend (fitted over the last
  2-4 weeks) to the target week captures acceleration that a single-point ratio
  misses, improving forecasts when the epidemic trajectory is non-stationary.

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516, target_end_date=2024-11-23
  Ratios computed for weeks 2024-10-19, 2024-10-26, 2024-11-02, 2024-11-09.
  Linear trend fitted over these ratios, extrapolated one step forward.
  forecast = extrapolated_ratio * seasonal_mean_target (≈ 4387 from 2023-11-25).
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
                    if (
                        seasonal_mean_last is not None
                        and seasonal_mean_last > 0
                    ):
                        ratio = last_obs / seasonal_mean_last
                        forecast = ratio * seasonal_mean_target
                    else:
                        forecast = last_obs
            else:
                # seasonal_mean_target is None or 0, fall back to last_obs
                forecast = last_obs

            forecast = max(0.0, forecast)
        else:
            # Long-lag branch: multi-year seasonal mean (parent algorithm)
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