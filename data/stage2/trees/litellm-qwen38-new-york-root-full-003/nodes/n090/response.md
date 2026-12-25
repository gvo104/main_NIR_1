

```python
"""
Recency-blended seasonal analogue for short-lag origins (0.75/0.25 weights).

For short-lag origins (lag_days <= 28), the current season's recent level
encodes information about season intensity that the one-year-prior analogue
alone misses. This implementation blends the mean of the last 4 weeks with
the seasonal analogue using 0.75 recency / 0.25 seasonal weights, shifting
toward the persistence baseline which outperforms the equal-weight blend.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28 (short-lag branch):
   a. Compute seasonal_analogue: find the row nearest to (target_end_date - 365 days);
      if within 21 days use its value, else fall back to sinusoid.
   b. Compute recent_mean: mean of the last min(4, n) admissions values.
   c. If n >= 2: prediction = 0.75 * recent_mean + 0.25 * seasonal_analogue.
   d. If n < 2: prediction = seasonal_analogue (fallback).
4. If lag_days > 28: use the windowed empirical analogue (±14-day uniform mean,
   sinusoid fallback).
5. Clip to max(0, prediction).

Deviation from parent: The short-lag blend weights are shifted from 0.5/0.5
to 0.75/0.25 (recency/seasonal) because the persistence baseline (MAE 370.46)
outperforms the parent's equal-weight blend (MAE 400.27), indicating the
seasonal analogue adds more error than signal at equal weight for 14-day-ahead
forecasts where the current season's level is the dominant predictor.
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
            # Short-lag branch: recency-blended seasonal analogue (0.75/0.25)
            # a. Compute seasonal_analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            if min_abs_days <= 21:
                seasonal_analogue = float(df["admissions"].values[idx])
            else:
                y = df["admissions"].values.astype(float)
                seasonal_analogue = sinusoid_fallback(df["date"], y, target_end_date, n)

            # b. Compute recent_mean: mean of last min(4, n) admissions values
            k = min(4, n)
            recent_mean = float(df["admissions"].values[-k:].mean())

            # c/d. Blend with 0.75 recency / 0.25 seasonal
            if n >= 2:
                pred = 0.75 * recent_mean + 0.25 * seasonal_analogue
            else:
                pred = seasonal_analogue

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```