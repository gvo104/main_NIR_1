

```python
"""
Adaptive damping based on trend direction consistency for weekly NY influenza
hospital admissions forecasting.

Mechanism:
1. Read task.json and history.csv. Compute gap_days = (target_end_date - last_obs_date).days.
2. If gap_days <= 21 and n >= 3:
   (a) Take last k = min(4, n) observations.
   (b) Compute OLS slope b over x = [0, 1, ..., k-1].
   (c) Compute consecutive differences: diffs[i] = y[i+1] - y[i].
   (d) Compute consistency:
       - If all diffs > 0: consistency = 1.0
       - If all diffs < 0: consistency = 1.0
       - Otherwise: consistency = max(pos_count, neg_count) / (k-1)
   (e) Set damping = 0.3 + 0.5 * consistency (range [0.3, 0.8]).
   (f) pred = recent[-1] + damping * gap_weeks * b.
3. If gap_days > 21: use seasonal analogue logic (find observation closest to
   target_end_date - 365 days within ±21 days; if not found, use sinusoid fallback).
4. Fallback: if n < 3, use persistence. If gap_weeks < 0.5, use persistence.
5. Clip to max(0, pred). Write to ./working/prediction.json.

Deviation from parent: The parent used a fixed 0.6 damping factor. This version
adapts the damping based on how consistent the recent trend direction is.
Fully consistent trends (all diffs same sign) get damping = 0.8, allowing more
momentum to pass through during coherent epidemic phases. Mixed/noisy trends get
damping as low as 0.3, preventing over-extrapolation when the signal is unreliable.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, admissions, target_end_date):
    """Sinusoid model as ultimate fallback when no seasonal analogue exists."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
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
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n < 1:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 21:
            if n < 3:
                # Fallback to persistence
                pred = float(df["admissions"].iloc[-1])
            else:
                # Adaptive damped linear trend on last k observations
                k = min(4, n)
                recent = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = recent.mean()
                Sxx = np.sum((x - x_mean) ** 2)
                Sxy = np.sum((x - x_mean) * (recent - y_mean))

                if Sxx == 0:
                    b = 0.0
                else:
                    b = Sxy / Sxx

                gap_weeks = gap_days / 7.0

                if gap_weeks < 0.5:
                    # Safety fallback: if the gap is very small, use persistence
                    pred = float(recent[-1])
                else:
                    # Compute consecutive differences
                    diffs = np.diff(recent)

                    # Compute trend direction consistency
                    if np.all(diffs > 0):
                        consistency = 1.0
                    elif np.all(diffs < 0):
                        consistency = 1.0
                    else:
                        pos_count = int(np.sum(diffs > 0))
                        neg_count = int(np.sum(diffs < 0))
                        consistency = max(pos_count, neg_count) / (k - 1)

                    # Adaptive damping: range [0.3, 0.8]
                    damping = 0.3 + 0.5 * consistency

                    pred = float(recent[-1] + damping * gap_weeks * b)
        else:
            # Seasonal analogue: find observation closest to target_end_date - 365 days
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                # No seasonal match within ±21 days; fall back to sinusoid
                pred = sinusoid_fallback(df["date"], df["admissions"], target_end_date)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```