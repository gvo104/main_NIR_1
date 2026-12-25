

```python
"""
Log-linear trend extrapolation for short-lag seasonal forecasting.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, n) observations.
     - Compute x_i = (date_i - first_of_window).days / 7 (time in weeks).
     - Compute y_i = log(1 + admissions_i).
     - Fit OLS: y = a + b*x.
     - Compute x_target = (target_end_date - first_of_window).days / 7.
     - forecast = exp(a + b * x_target) - 1.
     - Fallback: if n < 3, use last_obs directly.
     - Clip to max(0, forecast).
  3. Long-lag branch (target_lag_days > 21):
     - Multi-year seasonal mean anchored at target_end_date (unchanged from parent).
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Rationale:
  Epidemic admissions grow approximately exponentially, so a log-linear trend
  fitted to the last 6 weeks captures the acceleration that a constant-ratio
  assumption discards. This improves MAE on origins where the epidemic is in
  a rapid growth or decay phase, which characterizes most short-lag origins
  during seasonal transitions.

Control trace (target_lag_days=14, short-lag branch):
  Observations: 287, 261, 548, 1070, 1440, 2516
  x = [0, 1, 2, 3, 4, 5], y = log(1+[287,261,548,1070,1440,2516])
  OLS fit gives b ≈ 0.475, a ≈ 5.416
  x_target = 49/7 = 7
  forecast = exp(5.416 + 0.475*7) - 1 ≈ 6259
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
            # Short-lag branch: log-linear trend extrapolation
            n = len(df)
            window_size = min(6, n)

            if n < 3:
                # Fallback: not enough data for a meaningful trend
                forecast = last_obs
            else:
                # Take the last window_size observations
                window = df.iloc[-window_size:].reset_index(drop=True)

                # Compute x_i = (date_i - first_of_window).days / 7
                first_of_window = window["date"].iloc[0]
                x = ((window["date"] - first_of_window).dt.days / 7.0).values

                # Compute y_i = log(1 + admissions_i)
                y = np.log1p(window["admissions"].values.astype(float))

                # Fit OLS: y = a + b*x
                x_target = (target_end_date - first_of_window).days / 7.0

                # Use numpy polyfit for OLS (degree 1)
                # This gives [b, a] for y = b*x + a
                coeffs = np.polyfit(x, y, 1)
                b = coeffs[0]
                a = coeffs[1]

                # Forecast
                log_forecast = a + b * x_target
                forecast = np.exp(log_forecast) - 1.0
                forecast = max(0.0, forecast)

        else:
            # Long-lag branch: multi-year seasonal mean (unchanged from parent)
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