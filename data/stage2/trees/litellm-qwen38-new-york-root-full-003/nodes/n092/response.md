

```python
"""
Last-Observation Persistence for Short-Lag Origins with Seasonal Analogue for Long-Lag Origins.

Mechanism:
- For short-lag origins (lag_days <= 28): the most recent observation is used directly
  as the point forecast (pure persistence). The hypothesis is that when the last
  observation is close to the target date, it captures the current season's trajectory
  far better than a one-year-ago seasonal analogue.
- For long-lag origins (lag_days > 28): an exponentially weighted seasonal analogue is
  used. All history rows within ±21 days of (target_end_date - 365 days) are selected,
  and an exponentially weighted average with tau=7 days is computed. If no rows fall
  in the window, a sinusoid fallback is used.

Implementation:
1. Read task.json and history.csv.
2. Compute lag_days = (target_end_date - last_obs_date).days.
3. If lag_days <= 28: prediction = float(last row's admissions value).
4. If lag_days > 28:
   a. target_last_year = target_end_date - 365 days.
   b. Select all rows where |row_date - target_last_year| <= 21 days.
   c. For each selected row, compute weight w_i = exp(-|d_i| / 7.0).
   d. If at least 1 row selected: prediction = sum(w_i * y_i) / sum(w_i).
   e. If no rows selected: fall back to sinusoid.
5. Fallback: if n == 0, prediction = 0.0.
6. Clip: pred = max(0.0, pred).
7. Write to ./working/prediction.json.

Control check (short_lag case):
- target_end_date = 2024-11-23, last_obs = 2024-11-09, lag_days = 14
- 14 <= 28, so short-lag branch is taken.
- Prediction = 55.0 (admissions from 2024-11-09).

Deviation from parent: The short-lag branch is replaced from "single nearest empirical
analogue within ±21 days of one-year-ago" to "pure persistence (last observation value)".
The long-lag branch is unchanged.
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

        if lag_days <= 28:
            # Short-lag branch: pure persistence — use the last observation directly
            pred = float(df["admissions"].iloc[-1])
        else:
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

    pred = max(0.0, pred)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```