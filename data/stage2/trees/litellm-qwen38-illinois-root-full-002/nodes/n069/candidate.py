"""
Fourier seasonal regression for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Compute week index: t_i = (date_i - date_0).days / 7.0 for each row, where date_0 is the first row's date.
3. Construct design matrix X with columns: [1, t, sin(2*pi*t/52), cos(2*pi*t/52)].
4. Fit OLS: beta = np.linalg.lstsq(X, y, rcond=None)[0].
5. Compute t_forecast = (target_end_date - date_0).days / 7.0.
6. prediction = beta[0] + beta[1]*t_forecast + beta[2]*sin(2*pi*t_forecast/52) + beta[3]*cos(2*pi*t_forecast/52).
7. Fallback: if n < 10 or the design matrix is rank-deficient (np.linalg.matrix_rank(X) < 4) or prediction is not finite: prediction = last_obs.
8. Clamp to max(0, prediction).
9. Write to ./working/prediction.json.

Rationale: Uses all available history (83-138 rows spanning 1.5-2.5 flu seasons) to fit a
parametric model with intercept, linear trend, and one Fourier harmonic pair (period 52
weeks). This captures the annual flu cycle more robustly than two-point ratio scaling,
especially when the current season's trajectory deviates from last year's shape. For long
lags, the model extrapolates through the gap using the learned seasonal shape rather than
relying on a single analogue point.

Control check: target_end_date=2024-11-16, date_0=2022-10-01.
t_forecast = (2024-11-16 - 2022-10-01).days/7 = 777/7 = 111.0.
83 rows >= 10, design matrix is full rank (4), so regression branch taken.
The seasonal terms at t=111 correspond to the November upswing position in the annual
cycle. Prediction is finite, nonnegative, and uses all 83 observations.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs = float(df["admissions"].iloc[-1])

    # Step 2: Compute week index relative to first observation
    date_0 = df["date"].iloc[0]
    t = ((df["date"] - date_0).dt.days / 7.0).values.astype(np.float64)

    # Step 3: Construct design matrix [1, t, sin(2*pi*t/52), cos(2*pi*t/52)]
    X = np.column_stack(
        [
            np.ones(n),
            t,
            np.sin(2.0 * np.pi * t / 52.0),
            np.cos(2.0 * np.pi * t / 52.0),
        ]
    )

    y = df["admissions"].values.astype(np.float64)

    # Step 4-6: Fit OLS and compute prediction
    prediction = last_obs  # default fallback

    if n >= 10:
        rank = np.linalg.matrix_rank(X)
        if rank >= 4:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]

            # Step 5: Compute forecast week index
            t_forecast = (target_end_date - date_0).days / 7.0

            # Step 6: Compute prediction
            pred = (
                beta[0]
                + beta[1] * t_forecast
                + beta[2] * np.sin(2.0 * np.pi * t_forecast / 52.0)
                + beta[3] * np.cos(2.0 * np.pi * t_forecast / 52.0)
            )

            if np.isfinite(pred):
                prediction = pred

    # Step 8: Clamp to nonnegative
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 9: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
