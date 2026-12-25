

```python
"""
Quadratic trend extrapolation for short-lag origins in weekly US influenza hospital admissions forecasting.

Mechanism:
  - For short-lag origins (lag_days <= 28), fit a quadratic (degree 2) polynomial
    to the last min(5, len(df)) observations and extrapolate to target_end_date.
    This captures curvature (acceleration/deceleration) during the influenza season.
    The quadratic extrapolation is blended with the annual analogue (0.75/0.25).
  - For long-lag origins (lag_days > 28), retain the parent's interpolated
    persistence-analogue blend.

  Short-lag branch:
    1. Take last min(5, len(df)) rows.
    2. Fit np.polyfit(x, y, 2) where x is days from first observation in window.
    3. Extrapolate to target_x = (target_end_date - first_date).days.
    4. If leading coefficient > 0 (accelerating): use quadratic value directly (clip to 0).
       If leading coefficient <= 0 (decelerating): use quadratic value, but if it is
       below 0 or below window mean, use window mean instead.
    5. Blend: forecast = 0.75 * quad_extrap + 0.25 * annual_analogue.

  Long-lag branch (parent logic):
    forecast = w_p * persistence + (1 - w_p) * annual_analogue
    where w_p interpolates linearly from 1.0 (at lag=28) to 0.2 (at lag=178+).

Fallbacks:
  - If history has 0 rows, prediction is 0.0.
  - If fewer than 4 rows available, use linear fit on available rows (parent's approach).
  - If quadratic extrapolation is non-finite or negative, clip to 0.
  - If condition number of Vandermonde matrix exceeds 1e6, fall back to linear fit.
  - If annual analogue cannot be computed, set equal to persistence.
  - Ensure output is finite and nonnegative.

Deviation note: The direction specifies using the last 5 observations with a quadratic
fit, which is a direct upgrade from the parent's 4-point linear fit. The blend weight
is adjusted to 0.75/0.25 to give more weight to the local quadratic model.
"""

import json
import os
import math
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

    # Edge case: no history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Persistence: last observed value
    persistence = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Compute lag in days
    lag_days = (target_end_date - last_obs_date).days

    # Compute annual analogue
    anchor = target_end_date - pd.Timedelta(days=364)

    if len(df) >= 53:
        # Main mechanism: find observation closest to anchor date
        date_diffs = (df["date"] - anchor).abs()
        closest_idx = date_diffs.idxmin()
        annual = float(df.loc[closest_idx, "admissions"])
    else:
        # Fallback for short history: match by ISO week-of-year
        target_iso = target_end_date.isocalendar()
        target_week = int(target_iso[1])
        target_year = int(target_iso[0])

        iso_cal = df["date"].dt.isocalendar()
        df["_iso_week"] = iso_cal["week"].astype(int)
        df["_iso_year"] = iso_cal["year"].astype(int)

        candidates = df[
            (df["_iso_week"] == target_week) & (df["_iso_year"] != target_year)
        ]

        if len(candidates) > 0:
            candidates = candidates.sort_values("date", ascending=False)
            annual = float(candidates.iloc[0]["admissions"])
        else:
            # Last resort: closest to anchor regardless
            date_diffs = (df["date"] - anchor).abs()
            closest_idx = date_diffs.idxmin()
            annual = float(df.loc[closest_idx, "admissions"])

    # If annual is somehow not finite, fall back to persistence
    if not math.isfinite(annual):
        annual = persistence

    # Branch based on lag
    if lag_days <= 28:
        # Short-lag branch: quadratic trend extrapolation
        n_window = min(5, len(df))
        window = df.iloc[-n_window:].reset_index(drop=True)

        if n_window < 4:
            # Not enough points for a meaningful quadratic; use linear on available rows
            if n_window < 2:
                trend_forecast = float(window["admissions"].mean())
            else:
                first_date = window["date"].iloc[0]
                x = (window["date"] - first_date).dt.days.values.astype(float)
                y = window["admissions"].values.astype(float)
                slope, intercept = np.polyfit(x, y, 1)
                target_x = float((target_end_date - first_date).days)
                trend_extrap = slope * target_x + intercept
                if trend_extrap < 0:
                    trend_extrap = 0.0
                window_mean = float(y.mean())
                if slope < 0 and trend_extrap < window_mean:
                    trend_extrap = window_mean
                trend_forecast = trend_extrap
        else:
            # Day indices relative to first observation in window
            first_date = window["date"].iloc[0]
            x = (window["date"] - first_date).dt.days.values.astype(float)
            y = window["admissions"].values.astype(float)

            # Check condition number of Vandermonde matrix
            V = np.vander(x, N=3, increasing=True)
            cond = np.linalg.cond(V)

            if cond > 1e6:
                # Ill-conditioned: fall back to linear fit
                slope, intercept = np.polyfit(x, y, 1)
                target_x = float((target_end_date - first_date).days)
                trend_extrap = slope * target_x + intercept
                if trend_extrap < 0:
                    trend_extrap = 0.0
                window_mean = float(y.mean())
                if slope < 0 and trend_extrap < window_mean:
                    trend_extrap = window_mean
                trend_forecast = trend_extrap
            else:
                # Fit quadratic
                coeffs = np.polyfit(x, y, 2)
                a2 = coeffs[0]  # leading coefficient

                target_x = float((target_end_date - first_date).days)
                quad_extrap = a2 * target_x ** 2 + coeffs[1] * target_x + coeffs[2]

                window_mean = float(y.mean())

                if a2 > 0:
                    # Accelerating: use quadratic value directly
                    if quad_extrap < 0:
                        quad_extrap = 0.0
                    trend_forecast = quad_extrap
                else:
                    # Decelerating: guard against unreasonably low values
                    if quad_extrap < 0 or quad_extrap < window_mean:
                        trend_forecast = window_mean
                    else:
                        trend_forecast = quad_extrap

                # Final safety: ensure finite
                if not math.isfinite(trend_forecast):
                    trend_forecast = window_mean

        # Blend with annual analogue
        forecast = 0.75 * trend_forecast + 0.25 * annual
    else:
        # Long-lag branch: parent's interpolated persistence-analogue blend
        if lag_days <= 178:
            w_p = 1.0 - (lag_days - 28) / 150.0 * 0.8
        else:
            w_p = 0.2

        # Ensure weight is in [0, 1]
        w_p = max(0.0, min(1.0, w_p))

        forecast = w_p * persistence + (1.0 - w_p) * annual

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not math.isfinite(forecast):
        forecast = persistence

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```