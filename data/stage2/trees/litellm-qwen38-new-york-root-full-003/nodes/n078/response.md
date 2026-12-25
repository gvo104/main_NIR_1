

```python
"""
3-point OLS regression for short-lag trend, with seasonal analogue fallback for long lag.

Mechanism:
1. Read task.json to get target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21 (short-lag branch):
   a. If n >= 3: take last 3 admissions values y1, y2, y3. Fit OLS with x = [0, 1, 2].
      slope = sum((xi - xm)(yi - ym)) / sum((xi - xm)^2) where xm=1, ym=mean(y1,y2,y3)
      pred = slope * 3 + (ym - slope * 1)  (predict at x=3, one step beyond last obs)
   b. If n == 2: pred = last + 0.4 * (last - prev) (parent's damped slope)
   c. If n == 1: pred = last (persistence fallback)
5. If gap_days > 21 (long-lag branch): find the observation closest to
   (target_end_date - 365 days) within ±21 days; if found use that value,
   else fall back to the two-harmonic sinusoid model.
6. Clip to max(0, pred).
7. Write prediction.json.

Rationale: The 2-point damped slope (last + 0.4*(last - prev)) is equivalent to a
fixed-damping linear extrapolation that overreacts to a single noisy week.
During influenza onset or offset, one of the last two weeks can be an outlier,
causing the 2-point slope to be unstable. A 3-point OLS fit averages the trend
over three weekly intervals, yielding a more stable slope estimate and lower MAE
on origins with noisy recent data.

Deviation from parent: The short-lag branch now uses 3-point OLS when n >= 3,
replacing the 2-point damped slope. The long-lag branch and all fallbacks are
unchanged from the parent.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, admissions, target_end_date):
    """Two-harmonic sinusoid model as ultimate fallback when no seasonal analogue exists."""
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
            # Short-lag branch: 3-point OLS trend
            if n >= 3:
                y1 = float(df["admissions"].iloc[-3])
                y2 = float(df["admissions"].iloc[-2])
                y3 = float(df["admissions"].iloc[-1])
                # x = [0, 1, 2], xm = 1, ym = mean
                ym = (y1 + y2 + y3) / 3.0
                # slope = sum((xi - xm)(yi - ym)) / sum((xi - xm)^2)
                # = ((-1)(y1-ym) + (0)(y2-ym) + (1)(y3-ym)) / (1 + 0 + 1)
                slope = ((-1.0) * (y1 - ym) + 0.0 * (y2 - ym) + 1.0 * (y3 - ym)) / 2.0
                # Predict at x = 3: pred = slope * 3 + (ym - slope * 1)
                pred = slope * 3.0 + (ym - slope * 1.0)
            elif n == 2:
                last = float(df["admissions"].iloc[-1])
                prev = float(df["admissions"].iloc[-2])
                pred = last + 0.4 * (last - prev)
            else:
                # n == 1: persistence fallback
                pred = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: seasonal analogue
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