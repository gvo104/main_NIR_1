"""
Harmonic Regression with Annual Sinusoidal Cycle for weekly California influenza
hospital admissions forecasting.

Model: y = b0 + b1*t + b2*sin(2*pi*t/52) + b3*cos(2*pi*t/52)
              + b4*sin(4*pi*t/52) + b5*cos(4*pi*t/52)
where t = (date - first_date).days / 7 (week index from first observation).

Applicability: Lag-agnostic; uses full history to infer seasonal phase at any
target date. Requires minimum 60 rows for OLS; falls back to seasonal naive
(closest same-phase observation from prior year) if fewer rows are available.
Forecast is clipped to be nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd
from numpy.linalg import lstsq


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    first_date = dates[0]

    # Week index for each observation
    t = ((dates - first_date).days / 7.0).values

    # Week index for target
    t_target = (target_end_date - first_date).days / 7.0

    # Build design matrix: [1, t, sin(2pi*t/52), cos(2pi*t/52), sin(4pi*t/52), cos(4pi*t/52)]
    X = np.column_stack(
        [
            np.ones(n),
            t,
            np.sin(2.0 * np.pi * t / 52.0),
            np.cos(2.0 * np.pi * t / 52.0),
            np.sin(4.0 * np.pi * t / 52.0),
            np.cos(4.0 * np.pi * t / 52.0),
        ]
    )

    if n >= 60:
        # OLS via least squares
        coeffs, _, _, _ = lstsq(X, y, rcond=None)

        # Target design row
        x_target = np.array(
            [
                1.0,
                t_target,
                np.sin(2.0 * np.pi * t_target / 52.0),
                np.cos(2.0 * np.pi * t_target / 52.0),
                np.sin(4.0 * np.pi * t_target / 52.0),
                np.cos(4.0 * np.pi * t_target / 52.0),
            ]
        )

        prediction = float(x_target @ coeffs)
    else:
        # Seasonal naive fallback: use observation closest to same phase 52 weeks prior
        target_minus_52w = target_end_date - pd.Timedelta(days=364)
        date_diffs = np.abs((dates - target_minus_52w).days).values
        idx = int(np.argmin(date_diffs))
        prediction = float(y[idx])

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
