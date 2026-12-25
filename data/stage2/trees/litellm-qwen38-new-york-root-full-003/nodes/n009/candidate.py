"""
Empirical Seasonal Analogue for weekly NY influenza hospital admissions.

Mechanism: For long-lag origins where the target falls in peak flu season but
the last observation is in late spring, the actual observed value from the
same calendar week in the previous year captures the real seasonal amplitude
and is a more accurate seasonal reference than a parametric sinusoid fit.

Implementation:
1. Compute target_last_year = target_end_date - 365 days.
2. Find the history row with minimum |row_date - target_last_year|.
3. If min distance <= 21 days, use that row's admissions as the prediction.
4. If no row within 21 days (data gap), fall back to the sinusoid method:
   - >= 100 rows: two harmonics (5 params)
   - 52-99 rows: one harmonic (3 params)
   - < 52 rows: nearest observation to same week last year (no threshold)
5. Clip to max(0, pred).

Deviation from parent: The primary mechanism is now the empirical analogue
(same calendar week last year) rather than the sinusoid. The sinusoid is
retained only as a fallback for data gaps where no observation exists within
21 days of the target's one-year-prior date.
"""

import json
import os
import numpy as np
import pandas as pd


def sinusoid_fallback(dates, y, target_end_date, n):
    """Parent's sinusoid method used as fallback when no close analogue exists."""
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
        # Main mechanism: empirical seasonal analogue (same week last year)
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = (df["date"] - target_last_year).dt.days.values
        abs_days = np.abs(diffs)
        idx = int(np.argmin(abs_days))
        min_abs_days = int(abs_days[idx])

        if min_abs_days <= 21:
            # Close enough to use the empirical analogue directly
            pred = float(df["admissions"].values[idx])
        else:
            # No observation within 21 days of target_last_year; fall back to sinusoid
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
