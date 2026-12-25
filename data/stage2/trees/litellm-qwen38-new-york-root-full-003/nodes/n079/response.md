

```python
"""
Adaptive damping scaled by slope-to-level ratio for short-lag origins, with seasonal analogue fallback for long lag.

Mechanism:
1. Read task.json to get target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21 (short-lag branch):
   a. If n >= 2: last = admissions.iloc[-1], prev = admissions.iloc[-2].
      Compute slope = last - prev, level = max(last, 1.0), ratio = abs(slope) / level.
      Set adaptive damping:
        - if last == 0: ratio = 0, damping = 0.1 (conservative near-persistence)
        - elif ratio > 0.5: damping = 0.6 (rapid change, track trajectory)
        - elif ratio < 0.2: damping = 0.1 (stable, avoid over-correction)
        - else: damping = 0.4 (moderate, same as parent)
      pred = last + damping * slope.
   b. If n == 1: pred = float(admissions.iloc[-1]) (persistence fallback).
5. If gap_days > 21 (long-lag branch): find the observation closest to
   (target_end_date - 365 days) within ±21 days; if found use that value,
   else fall back to the two-harmonic sinusoid model.
6. Clip to max(0, pred).
7. Write prediction.json.

Rationale: The fixed 0.4 damping is suboptimal across the influenza season.
During rapid ramp-up or decline (|slope|/level > 0.5), higher damping (0.6)
better tracks the true trajectory. During stable periods (|slope|/level < 0.2),
lower damping (0.1) avoids over-correction from noise. This adaptive rule
should reduce MAE by matching forecast aggressiveness to the actual rate of
seasonal change.

Deviation from parent: The only change is in the short-lag branch (gap_days <= 21),
replacing the fixed 0.4 damping with an adaptive rule based on the
slope-to-level ratio of the last two observations.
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
            # Short-lag branch: adaptive damped linear trend
            if n >= 2:
                last = float(df["admissions"].iloc[-1])
                prev = float(df["admissions"].iloc[-2])
                slope = last - prev

                if last == 0:
                    # Fallback: conservative near-persistence
                    ratio = 0.0
                    damping = 0.1
                else:
                    level = max(last, 1.0)
                    ratio = abs(slope) / level
                    if ratio > 0.5:
                        damping = 0.6
                    elif ratio < 0.2:
                        damping = 0.1
                    else:
                        damping = 0.4

                pred = last + damping * slope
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