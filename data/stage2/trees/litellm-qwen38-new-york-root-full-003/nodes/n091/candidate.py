"""
Linear trend extrapolation for short-lag origins.

For short-lag origins (lag_days <= 28), a linear trend fitted to the last
6 observations and extrapolated one week forward captures the season's
momentum. This is a momentum-based mechanism that naturally adapts to
ramping or declining seasons, unlike a flat mean or single seasonal analogue.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28 (short-lag branch):
   a. Let k = min(6, n). Take the last k (date, admissions) pairs.
   b. Assign x = 0, 1, ..., k-1 to these points (oldest to newest).
   c. Fit OLS: y = intercept + slope * x.
   d. Extrapolate: trend_pred = intercept + slope * k (one step beyond last point).
   e. prediction = max(0.0, trend_pred).
   f. Fallback: if k < 3, use the last observation value directly.
4. If lag_days > 28: use the same windowed empirical analogue (±14-day uniform mean,
   sinusoid fallback) as parent.
5. Clip to max(0, prediction).

Deviation from parent: The short-lag branch now uses a linear trend extrapolation
instead of blending recent mean with seasonal analogue. This captures the
direction and magnitude of the current season's trajectory, providing a more
balanced estimate between the last observation (which may overestimate if the
spike is transient) and a flat recent mean (which underestimates during ramps).
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Sinusoid method used as fallback when no close analogue exists."""
    doy = dates.dt.dayofyear.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
                np.sin(4 * np.pi * doy / 365.25),
                np.cos(4 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
                np.sin(4 * np.pi * target_doy / 365.25),
                np.cos(4 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    elif n >= 52:
        X = np.column_stack(
            [
                np.ones(n),
                np.sin(2 * np.pi * doy / 365.25),
                np.cos(2 * np.pi * doy / 365.25),
            ]
        )
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        target_X = np.array(
            [
                1.0,
                np.sin(2 * np.pi * target_doy / 365.25),
                np.cos(2 * np.pi * target_doy / 365.25),
            ]
        )
        pred = float(target_X @ coeffs)
    else:
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((dates - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    return pred


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        lag_days = (target_end_date - last_obs_date).days

        if lag_days > 28:
            # Long-lag branch: windowed empirical analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            mask = abs_days <= 14

            if mask.any():
                pred = float(df["admissions"].values[mask].mean())
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)
        else:
            # Short-lag branch: linear trend extrapolation
            k = min(6, n)

            if k < 3:
                pred = float(df["admissions"].iloc[-1])
            else:
                y = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = np.sum((x - x_mean) ** 2)

                if Sxx == 0:
                    pred = float(y[-1])
                else:
                    Sxy = np.sum((x - x_mean) * (y - y_mean))
                    slope = Sxy / Sxx
                    intercept = y_mean - slope * x_mean

                    if np.isnan(slope) or np.isinf(slope):
                        pred = float(y[-1])
                    else:
                        trend_pred = intercept + slope * k
                        pred = max(0.0, trend_pred)

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
