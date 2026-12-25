"""
Two-Harmonic Seasonal Sinusoid for weekly NY influenza hospital admissions.

Mechanism: Fit a parametric seasonal curve using Fourier harmonics via least squares.
- >= 100 rows: two harmonics (5 parameters: intercept, sin1, cos1, sin2, cos2)
- 52-99 rows: one harmonic (3 parameters: intercept, sin1, cos1)
- < 52 rows: annual analogue (nearest observation to same week last year)

The model captures the annual influenza seasonality (winter peak, summer trough)
and can predict any target date regardless of data gap length.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Compute day-of-year for each history date
    doy = df["date"].dt.dayofyear.values.astype(float)
    y = df["admissions"].values.astype(float)

    # Target day of year
    target_doy = float(target_end_date.dayofyear)

    if n >= 100:
        # Two harmonics: 5 parameters (intercept, sin1, cos1, sin2, cos2)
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
        # One harmonic: 3 parameters (intercept, sin1, cos1)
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
        # Annual analogue: nearest observation to same week last year
        target_last_year = target_end_date - pd.Timedelta(days=365)
        diffs = np.abs((df["date"] - target_last_year).dt.days.values)
        idx = int(np.argmin(diffs))
        pred = float(y[idx])

    # Clip to nonnegative
    pred = max(0.0, pred)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


if __name__ == "__main__":
    main()
