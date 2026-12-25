

```python
"""
Multi-Year Seasonal Average for Long-Lag Origins.

Mechanism: For long-lag origins (lag_days > 28), we compute exponentially weighted
seasonal analogue estimates for up to 3 prior years (k=1,2,3) and take the unweighted
mean across all available years. This reduces single-year variance by leveraging
multiple independent seasonal estimates when history spans multiple flu seasons.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28: prediction = last observation (persistence).
4. If lag_days > 28 (long-lag branch):
   For k = 1, 2, 3:
     a. anchor_k = target_end_date - 365*k days.
     b. Select all rows with |row_date - anchor_k| <= 21 days.
     c. Compute exponentially weighted average (tau=7) for the selected rows.
     d. If non-empty, add to list of year estimates.
   If list non-empty: prediction = mean of all year estimates (equal weight).
   If list empty: fall back to sinusoid.
5. Clip: pred = max(0.0, pred).
6. Write to ./working/prediction.json.

Deviation from parent: The long-lag branch now averages across multiple prior years
(k=1,2,3) instead of only using k=1. Each year's estimate uses the same ±21-day
exponentially weighted window (tau=7). Years with no data in the window are skipped.
The final prediction is the unweighted mean of all available year estimates.
The short-lag branch (lag_days <= 28) now uses simple persistence (last observation)
as specified by the direction, rather than the parent's nearest-analogue approach.

Control check (long_lag case):
- target_end_date = 2024-11-16, last_obs = 2024-04-27, lag_days = 203 → long-lag branch
- k=1: anchor = 2023-11-16, captures 2023-11-18 (admissions=123), EWA = 123.0
- k=2: anchor = 2022-11-16, captures rows in 2022-10-26 to 2022-12-07 (if available)
- k=3: anchor = 2021-11-16, no data (history starts 2022-10-01), skipped
- Prediction = mean of available year estimates (at least 123.0 from k=1)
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
            # Long-lag branch: multi-year exponentially weighted seasonal analogue
            year_estimates = []
            for k in range(1, 4):
                anchor_k = target_end_date - pd.Timedelta(days=365 * k)
                diffs = (df["date"] - anchor_k).dt.days.values
                abs_days = np.abs(diffs)
                mask = abs_days <= 21

                if mask.any():
                    selected_days = abs_days[mask]
                    selected_y = df["admissions"].values[mask].astype(float)
                    weights = np.exp(-selected_days / 7.0)
                    weight_sum = weights.sum()
                    if weight_sum > 0:
                        year_est = float(np.sum(weights * selected_y) / weight_sum)
                        year_estimates.append(year_est)

            if year_estimates:
                pred = float(np.mean(year_estimates))
            else:
                y = df["admissions"].values.astype(float)
                pred = sinusoid_fallback(df["date"], y, target_end_date, n)
        else:
            # Short-lag branch: persistence (last observation)
            pred = float(df["admissions"].iloc[-1])

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```