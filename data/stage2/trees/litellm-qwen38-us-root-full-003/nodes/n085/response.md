

```python
"""
Short-lag quadratic ratio trend extrapolation for weekly US influenza hospital admissions.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     a. Compute seasonal_mean_target using compute_seasonal_mean (multi-year
        same-calendar-week mean anchored at target_end_date).
     b. Compute ratios for the last up to 4 weeks: ratio_t = obs_t / seasonal_mean_t,
        collecting only weeks where the observation exists (within 4 days) and
        seasonal_mean_t is not None and > 0.
     c. Reverse to oldest-to-newest order. Let n = len(ratios).
     d. If n >= 3: fit degree-2 polynomial (quadratic) via np.polyfit to capture
        acceleration/deceleration in the epidemic trajectory. If coefficients are
        not all finite, fall back to degree-1.
     e. If n == 2: fit degree-1 (linear) polynomial.
     f. If n == 1: single-ratio fallback (last_obs / seasonal_mean_last * seasonal_mean_target).
     g. If n == 0 or seasonal_mean_target is None/0: fall back to last_obs.
     h. forecast = extrapolated_ratio * seasonal_mean_target; clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  During rapid epidemic growth or decay, the ratio of observations to their
  same-calendar-week historical means follows a non-linear trajectory. A quadratic
  fit captures acceleration that a linear trend misses, producing higher (or lower)
  extrapolated ratios that better match the true next-week value during non-linear
  epidemic phases.

Deviation from parent:
  The parent uses a linear (degree-1) polynomial for all n >= 2. This version
  uses a quadratic (degree-2) polynomial when n >= 3, with fallback to degree-1
  if the quadratic fit produces non-finite coefficients. This captures the
  accelerating trajectory visible in short-lag origins (e.g., admissions roughly
  doubling over 4 weeks).

Control trace (target_lag_days=14, short-lag branch):
  last_obs_date=2024-11-09, last_obs=2516, target_end_date=2024-11-23
  Ratios computed for weeks 2024-10-19, 2024-10-26, 2024-11-02, 2024-11-09.
  With n=4 (>=3), quadratic fitted and extrapolated one step forward to x=4.
  The quadratic captures the accelerating ratio trend (0.906 at last week).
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
            # Short-lag branch: quadratic ratio trend extrapolation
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

                if n >= 3:
                    # Fit quadratic (degree-2) polynomial
                    x = np.arange(n, dtype=float)
                    y = np.array(ratios, dtype=float)
                    coeffs = np.polyfit(x, y, 2)
                    if not np.all(np.isfinite(coeffs)):
                        # Fall back to degree-1 if quadratic is ill-conditioned
                        coeffs = np.polyfit(x, y, 1)
                    extrapolated_ratio = float(np.polyval(coeffs, n))
                    forecast = extrapolated_ratio * seasonal_mean_target
                elif n == 2:
                    # Fit linear (degree-1) polynomial
                    x = np.arange(n, dtype=float)
                    y = np.array(ratios, dtype=float)
                    coeffs = np.polyfit(x, y, 1)
                    extrapolated_ratio = float(np.polyval(coeffs, n))
                    forecast = extrapolated_ratio * seasonal_mean_target
                elif n == 1:
                    # Single-ratio fallback
                    seasonal_mean_last = compute_seasonal_mean(
                        df, last_obs_date, first_date
                    )
                    if seasonal_mean_last is not None and seasonal_mean_last > 0:
                        ratio = last_obs / seasonal_mean_last
                        forecast = ratio * seasonal_mean_target
                    else:
                        forecast = last_obs
                else:
                    # n == 0: no valid ratios
                    forecast = last_obs
            else:
                # seasonal_mean_target is None or 0, fall back to last_obs
                forecast = last_obs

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