

```python
"""
Blend damped trend with seasonal analogue for short lag, with seasonal analogue fallback for long lag.

Mechanism:
1. Compute gap_days = (target_end_date - last_obs_date).days
2. If gap_days <= 21 and n >= 3:
   (a) Compute trend_pred: OLS on last min(4, n) points, extrapolate 0.6*gap_weeks*b from last value, clip to 0.
   (b) Compute seasonal_pred: find observation closest to (target_end_date - 365 days) within ±21 days.
   (c) If seasonal_pred is not None and seasonal_pred > 0: pred = 0.5 * trend_pred + 0.5 * seasonal_pred
       Else: pred = trend_pred
3. If gap_days > 21: use parent's seasonal analogue logic (find closest to target-365 within ±21, else sinusoid).
4. If n < 3 (and gap_days <= 21), use persistence.
5. Clip to max(0, pred).

Rationale: During epidemic onset, linear trend extrapolation under-predicts because it captures
only local slope while ignoring seasonal magnitude. Blending with the prior-year same-week value
anchors the forecast to the expected seasonal level, reducing MAE on short-lag origins where the
epidemic is ramping.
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
                # (a) Compute trend_pred
                k = min(4, n)
                recent = df["admissions"].values[-k:].astype(float)
                x = np.arange(k, dtype=float)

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
                    trend_pred = float(recent[-1])
                else:
                    trend_pred = float(recent[-1] + 0.6 * gap_weeks * b)

                trend_pred = max(0.0, trend_pred)

                # (b) Compute seasonal_pred
                target_last_year = target_end_date - pd.Timedelta(days=365)
                diffs = np.abs((df["date"] - target_last_year).dt.days.values)
                idx = int(np.argmin(diffs))

                if diffs[idx] <= 21:
                    seasonal_pred = float(df["admissions"].values[idx])
                else:
                    seasonal_pred = None

                # (c) Blend
                if seasonal_pred is not None and seasonal_pred > 0:
                    pred = 0.5 * trend_pred + 0.5 * seasonal_pred
                else:
                    pred = trend_pred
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