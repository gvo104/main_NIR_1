"""
Linear trend extrapolation with lag-based switching.

Mechanism:
  1. Compute target_lag_days = (target_end_date - last_obs_date).days.
  2. Short-lag branch (target_lag_days <= 21):
     - Take the last min(6, len(df)) observations.
     - Assign x = week offset from last observation (0, -1, -2, ...).
     - Fit y = a + b*x via numpy.polyfit(x, y, 1).
     - Extrapolate to x = target_lag_days / 7.0.
     - Clip forecast to max(0, predicted).
     - Fallback: if fewer than 3 observations, use the last observation value.
  3. Long-lag branch (target_lag_days > 21):
     - Use the parent's seasonal mean algorithm: anchor at target_end_date - 364*k,
       collect matches within 4 days, average them.
     - Fallback: 1 match use it; 0 matches use median of history.
  4. Ensure forecast is finite and nonnegative.

Applicability:
  For short-lag origins (28/35), the recent level and trend are far more
  informative than a same-calendar-week value from 52+ weeks prior. The linear
  trend captures seasonal acceleration/deceleration in the current season.
  For long-lag origins, recent observations are too stale to extrapolate from,
  so the seasonal mean is retained as a robust fallback.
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
            # Short-lag branch: linear trend extrapolation
            n_points = min(6, len(df))
            recent = df.iloc[-n_points:].reset_index(drop=True)

            if len(recent) < 3:
                # Fallback: use last observation
                forecast = float(recent["admissions"].iloc[-1])
            else:
                # Assign x = week offset from last observation (0, -1, -2, ...)
                x = np.arange(
                    n_points - 1, -1, -1, dtype=float
                )  # [n-1, n-2, ..., 1, 0]
                # Wait: x should be [0, -1, -2, ...] for last, second-to-last, etc.
                # Last observation has x=0, one before has x=-1, etc.
                x = -np.arange(n_points - 1, -1, -1, dtype=float)  # [0, -1, -2, ...]
                # Actually let's be explicit:
                # Index 0 in recent = oldest of the recent, index n-1 = newest
                # x for index i = (i - (n-1)) = i - n + 1
                # So x = [-n+1, -n+2, ..., -1, 0]
                x = np.arange(n_points) - (
                    n_points - 1
                )  # [-5, -4, -3, -2, -1, 0] for n=6

                y = recent["admissions"].values.astype(float)

                # Fit linear: y = a + b*x
                coeffs = np.polyfit(x, y, 1)  # returns [b, a]
                b, a = coeffs[0], coeffs[1]

                # Extrapolate to x = target_lag_days / 7.0
                x_future = target_lag_days / 7.0
                predicted = a + b * x_future

                forecast = max(0.0, float(predicted))
        else:
            # Long-lag branch: multi-year seasonal mean (parent algorithm)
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
