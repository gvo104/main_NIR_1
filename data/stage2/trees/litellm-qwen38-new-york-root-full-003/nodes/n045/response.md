

```python
"""
Exponentially Weighted Seasonal Analogue for weekly NY influenza hospital admissions.

Mechanism: For long-lag origins (lag_days > 28), we select all history rows within
±21 days of (target_end_date - 365 days) and compute an exponentially weighted average
with tau=7 days. This concentrates weight on observations closest to the one-year-prior
date, reducing variance from edge-of-window noise compared to uniform averaging.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days > 28 (long-lag branch):
   a. target_last_year = target_end_date - 365 days.
   b. Select all rows where |row_date - target_last_year| <= 21 days.
   c. For each selected row, compute weight w_i = exp(-|d_i| / 7.0)
      where d_i = (row_date - target_last_year).days.
   d. If at least 1 row selected: prediction = sum(w_i * y_i) / sum(w_i).
   e. If no rows selected: fall back to sinusoid.
4. If lag_days <= 28: use short-lag branch (single nearest within 21 days, else sinusoid).
5. Clip to max(0, prediction).

Deviation from parent: The long-lag branch now uses a ±21-day window with exponential
decay weighting (tau=7) instead of a ±14-day uniform mean. This gives closer
observations proportionally more influence, better reflecting proximity relevance
for peak-season estimation.

Control check (long_lag case):
- target_end_date = 2024-11-16, last_obs = 2024-04-27, lag_days = 203 → long-lag branch
- target_last_year = 2023-11-16
- Row 2023-11-18 (admissions=123): |d| = 2 days, weight = exp(-2/7) ≈ 0.7558
- No other rows within ±21 days of 2023-11-16
- Prediction = (0.7558 * 123) / 0.7558 = 123.0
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
            # Long-lag branch: exponentially weighted seasonal analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            mask = abs_days <= 21

            if mask.any():
                selected_days = abs_days[mask]
                selected_y = df["admissions"].values[mask].astype(float)
                weights = np.exp(-selected_days / 7.0)
                weight_sum = weights.sum()
                if weight_sum > 0:
                    pred = float(np.sum(weights * selected_y) / weight_sum)
                else:
                    y = df["admissions"].values.astype(float)
                    pred = sinusoid_fallback(df["date"], y, target_end_date, n)
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)
        else:
            # Short-lag branch: single nearest empirical analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = (df["date"] - target_last_year).dt.days.values
            abs_days = np.abs(diffs)
            idx = int(np.argmin(abs_days))
            min_abs_days = int(abs_days[idx])

            if min_abs_days <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```