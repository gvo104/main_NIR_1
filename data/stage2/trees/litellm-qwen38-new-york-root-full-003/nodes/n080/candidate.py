"""
Pure seasonal analogue for long-lag origins.

Mechanism:
1. Read task.json for target_end_date. Read history.csv, sort by date.
2. If n < 1, predict 0.
3. Compute gap_days = (target_end_date - last_obs_date).days.
4. If gap_days <= 21: pred = last observed admissions (pure persistence).
5. If gap_days > 21:
   a. Compute target_last_year = target_end_date - 365 days.
   b. Find the observation in history whose date is closest to target_last_year.
   c. If within ±21 days: pred = that observation's admissions value.
   d. If not within ±21 days, widen search to ±35 days.
   e. If still not found, fall back to the parent's sinusoid_pred
      (one-harmonic if n>=52, two-harmonic if n>=100, closest-to-target-365 if n<52).
6. Clip to max(0, pred). Write prediction.json.

Rationale: n018 (pure persistence + pure analogue, MAE 349.74) outperformed
n039 (persistence + sinusoid-analogue blend, MAE 381.58) by 32 points, directly
showing the sinusoid blend is harmful on long-lag origins. The sinusoid fitted
on Oct-Apr data is poorly calibrated for November targets and the blend pulls
the forecast away from the true seasonal level.

Control trace (sample n080):
- target_end_date = 2024-11-16, last_obs = 2024-04-27, gap = 203 days > 21
- target_last_year = 2023-11-17
- Closest observation: 2023-11-18 (diff = 1 day, within ±21)
- pred = 123 (matches expected check)
"""

import json
import os
import numpy as np
import pandas as pd


def compute_sinusoid_fallback(dates, admissions, target_end_date):
    """Fit a parametric sinusoid model and evaluate at target dayofyear.
    Used only as fallback when no seasonal analogue is found within ±35 days."""
    n = len(dates)
    doy = dates.dt.dayofyear.values.astype(float)
    y = admissions.values.astype(float)
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        # Two-harmonic sinusoid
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
        # One-harmonic sinusoid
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
        # Fallback for n < 52: use closest-to-target-365 value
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
            # Pure persistence: use the single most recent observation
            pred = float(df["admissions"].iloc[-1])
        else:
            # Long-lag branch: pure seasonal analogue
            target_last_year = target_end_date - pd.Timedelta(days=365)
            diffs = np.abs((df["date"] - target_last_year).dt.days.values)
            idx = int(np.argmin(diffs))

            if diffs[idx] <= 21:
                # Closest observation within ±21 days: use it directly
                pred = float(df["admissions"].values[idx])
            elif diffs[idx] <= 35:
                # Widen to ±35 days: still use the closest
                pred = float(df["admissions"].values[idx])
            else:
                # No seasonal match within ±35 days; fall back to sinusoid
                pred = compute_sinusoid_fallback(
                    df["date"], df["admissions"], target_end_date
                )

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
