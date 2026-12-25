

```python
"""
Short-lag seasonal-ratio persistence for weekly NY influenza hospital admissions.

Mechanism:
1. Compute lag_days = (target_end_date - last_obs_date).days
2. If lag_days <= 28 (short-lag branch):
   - target_prev = target_end_date - 364 days (52-week calendar shift)
   - last_prev = last_date - 364 days
   - Find nearest history date to target_prev within 28 days -> target_y
   - Find nearest history date to last_prev within 28 days -> base_y
   - Ties in nearest-date selection choose the earlier date
   - If both exist and base_y > 0: ratio = target_y / base_y, clipped to [0.25, 4.0]
     pred = last_y * ratio
   - Else: pred = last_y (persistence fallback)
3. If lag_days > 28 (long-lag branch):
   - Use empirical seasonal analogue (nearest to target_end_date - 365 days within 21 days)
   - Fallback to sinusoid if no close analogue
4. Clip to max(0, pred)

Rationale: For the 28 origins with a 14-day lag, the last released week is the
strongest level signal, but persistence discards the prior-year week-to-week
change. When the prior-year growth ratio is stable, scaling the last observation
by that ratio captures seasonal dynamics that pure persistence ignores.

Deviation from parent: The short-lag branch now uses a seasonal ratio
(target prior-year value / last prior-year value) to scale the last observation.
The long-lag branch and all input/output handling are unchanged.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_date(dates, target_date, max_days=28):
    """Find the index of the nearest date to target_date within max_days.
    Ties choose the earlier date. Returns None if no date within max_days."""
    diffs = (dates - target_date).dt.days.values
    abs_days = np.abs(diffs)
    min_abs = np.min(abs_days)
    if min_abs > max_days:
        return None
    # Find all indices with minimum absolute difference
    mask = abs_days == min_abs
    candidates = np.where(mask)[0]
    # Since dates are sorted ascending, earlier date = smaller index
    return int(candidates[0])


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
        # For very short histories, use nearest observation to same week last year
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

    if n == 0:
        pred = 0.0
    else:
        last_obs_date = df["date"].iloc[-1]
        last_y = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 28:
            # Short-lag: seasonal-ratio persistence
            target_prev = target_end_date - pd.Timedelta(days=364)
            last_prev = last_obs_date - pd.Timedelta(days=364)

            idx_target = find_nearest_date(df["date"], target_prev, max_days=28)
            idx_base = find_nearest_date(df["date"], last_prev, max_days=28)

            if idx_target is not None and idx_base is not None:
                target_y = float(df["admissions"].iloc[idx_target])
                base_y = float(df["admissions"].iloc[idx_base])
                if base_y > 0:
                    ratio = target_y / base_y
                    ratio = min(max(ratio, 0.25), 4.0)
                    pred = last_y * ratio
                else:
                    pred = last_y
            else:
                pred = last_y
        else:
            # Long-lag: use empirical seasonal analogue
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

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
```