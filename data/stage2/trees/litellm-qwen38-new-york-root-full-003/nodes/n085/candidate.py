"""
Seasonal ratio projection for short-lag origins.

Mechanism:
1. Read task.json and history.csv.
2. Compute gap_days = (target_end_date - last_obs_date).days.
3. If gap_days <= 21 (short-lag):
   a. Find ly_target: closest observation to (target_end_date - 365d) within ±21 days.
   b. Find ly_last: closest observation to (last_obs_date - 365d) within ±21 days.
   c. If both found and ly_last > 0: ratio = last_obs_admissions / ly_last.
      If 0.1 <= ratio <= 10: pred = ly_target * ratio.
      Else: fall through to damped trend.
   d. Fallback (damped trend): fit linear trend on last min(4,n) observations,
      pred = last + 0.6 * slope. If n < 3, pred = last.
4. If gap_days > 21 (long-lag):
   Use unscaled seasonal analogue (closest obs to target_end_date - 365d within ±21d).
   If none found within tolerance, use sinusoid fallback.
5. Clip to max(0, pred).

Deviation from parent: The short-lag case now uses the multiplicative seasonal
ratio method (ly_target * (last_obs / ly_last)) instead of a damped linear trend.
The long-lag case uses the unscaled seasonal analogue without the parent's ratio
scaling, per the direction's specification.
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


def damped_trend_fallback(df, n):
    """Damped linear trend on last min(4, n) observations."""
    if n < 3:
        return float(df["admissions"].iloc[-1])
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

    return float(recent[-1] + 0.6 * b)


def find_closest_obs(df, target_date, tolerance_days=21):
    """Find the observation closest to target_date within tolerance_days.
    Returns (value, date) or (None, None) if not found."""
    diffs = np.abs((df["date"] - target_date).dt.days.values)
    idx = int(np.argmin(diffs))
    if diffs[idx] <= tolerance_days:
        return float(df["admissions"].values[idx]), df["date"].iloc[idx]
    return None, None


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
        last_obs_admissions = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_obs_date).days

        if gap_days <= 21:
            # Short-lag: multiplicative seasonal ratio
            # (a) Find ly_target: closest obs to (target_end_date - 365d)
            ly_target_date = target_end_date - pd.Timedelta(days=365)
            ly_target_val, _ = find_closest_obs(df, ly_target_date, tolerance_days=21)

            # (b) Find ly_last: closest obs to (last_obs_date - 365d)
            ly_last_date = last_obs_date - pd.Timedelta(days=365)
            ly_last_val, _ = find_closest_obs(df, ly_last_date, tolerance_days=21)

            # (c) Apply ratio if conditions met
            if (
                ly_target_val is not None
                and ly_last_val is not None
                and ly_last_val > 0
            ):
                ratio = last_obs_admissions / ly_last_val
                if np.isfinite(ratio) and 0.1 <= ratio <= 10.0:
                    pred = ly_target_val * ratio
                else:
                    pred = damped_trend_fallback(df, n)
            else:
                # (d) Fallback: damped trend
                pred = damped_trend_fallback(df, n)
        else:
            # Long-lag: unscaled seasonal analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                pred = float(df["admissions"].values[idx])
            else:
                pred = sinusoid_fallback(df["date"], df["admissions"], target_end_date)

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
