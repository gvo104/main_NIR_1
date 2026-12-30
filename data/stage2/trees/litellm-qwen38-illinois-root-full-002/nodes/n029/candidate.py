"""
Quadratic trend extrapolation for short lags with seasonal analogue fallback.

Mechanism:
  - Compute target_lag_days from last observation date to target_end_date.
  - If target_lag_days <= 14:
    - Take the last min(6, n_rows) observations.
    - If n_rows >= 5: fit degree-2 polynomial (np.polyfit with deg=2) on x=arange(n_trend).
      Extrapolate to x = n_trend (one step beyond last observation).
      Safety: if prediction < 0 or prediction > 3 * y[-1], fall back to linear fit.
    - If n_rows >= 3 but < 5: fit linear (degree-1) polynomial, extrapolate to x = n_trend.
    - If n_rows < 3: prediction = last observed value.
  - If target_lag_days > 14:
    - Use seasonal analogue (closest obs to target_end_date-365 within ±14 days,
      else mean of 3 nearest, else same-month median for n<53).
  - Fallback: if all admissions are zero, prediction = 0.0. If non-finite, set to 0.0.

Applicability:
  - The quadratic captures curvature in epidemic curves (acceleration during growth,
    deceleration during decline) that a linear fit cannot.
  - For the check case [2,1,5,12,27,34], the quadratic predicts 52 vs linear's 38,
    better capturing the upward acceleration of the epidemic.

Deviation note:
  - The safety check (prediction > 3 * y[-1]) prevents the quadratic from overshooting
    in cases where curvature is negative (declining epidemic) and the quadratic would
    predict an unreasonably large value. In such cases, the linear fallback is used.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    else:
        # Check if all admissions are zero
        if df["admissions"].sum() == 0:
            prediction = 0.0
        else:
            last_obs_date = df["date"].iloc[-1]
            target_lag_days = (target_end_date - last_obs_date).days

            if target_lag_days <= 14:
                # Trend extrapolation
                n_trend = min(6, n_rows)
                if n_rows >= 5:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    # Fit quadratic: y = a*x^2 + b*x + c
                    coeffs = np.polyfit(x, y, 2)
                    prediction_quad = (
                        coeffs[0] * n_trend**2 + coeffs[1] * n_trend + coeffs[2]
                    )

                    # Safety checks
                    if prediction_quad < 0 or prediction_quad > 3 * y[-1]:
                        # Fall back to linear
                        slope, intercept = np.polyfit(x, y, 1)
                        prediction = intercept + slope * n_trend
                        prediction = max(0.0, prediction)
                    else:
                        prediction = prediction_quad
                elif n_rows >= 3:
                    y = df["admissions"].iloc[-n_trend:].values.astype(float)
                    x = np.arange(n_trend, dtype=float)
                    slope, intercept = np.polyfit(x, y, 1)
                    prediction = intercept + slope * n_trend
                    prediction = max(0.0, prediction)
                else:
                    prediction = float(df["admissions"].iloc[-1])
            else:
                # Seasonal analogue
                if n_rows < 53:
                    target_month = target_end_date.month
                    months_in_range = {
                        ((target_month - 1) % 12) + 1,
                        target_month,
                        ((target_month + 1) % 12) + 1,
                    }
                    mask = df["date"].dt.month.isin(months_in_range)
                    if mask.sum() > 0:
                        prediction = float(df.loc[mask, "admissions"].median())
                    else:
                        prediction = float(df["admissions"].median())
                else:
                    target_minus_1yr = target_end_date - pd.Timedelta(days=365)
                    date_diffs = (df["date"] - target_minus_1yr).abs()
                    closest_idx = date_diffs.idxmin()
                    closest_diff = date_diffs[closest_idx]

                    if closest_diff <= pd.Timedelta(days=14):
                        prediction = float(df.loc[closest_idx, "admissions"])
                    else:
                        n_nearest = min(3, n_rows)
                        nearest_indices = date_diffs.nsmallest(n_nearest).index
                        prediction = float(df.loc[nearest_indices, "admissions"].mean())

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
