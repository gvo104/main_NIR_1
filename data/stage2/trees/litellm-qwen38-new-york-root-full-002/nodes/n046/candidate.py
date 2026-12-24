"""
Short-lag persistence with seasonal-kernel prior.

Mechanism:
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60 (short-lag branch):
    L = last observed admissions value.
    P = target_end_date - 364 days (approximate same week last year).
    Seasonal set = rows with |date - P| <= 21 days.
    If nonempty: S = weighted mean of admissions with w = exp(-|date - P| / 14 days).
      If weight sum is zero or not finite, use unweighted mean.
    If no seasonal set: fallback to median of same month previous year,
      then median of all rows, then L.
    Forecast = 0.8 * L + 0.2 * S.
- If lag_days > 60 (long-lag branch): keep parent's annual-analogue hierarchy.

Rationale: For 14-day-lag origins the last value is strongest, but blending with
a small seasonal prior (20% weight) reduces repeated pure-persistence forecasts
and lowers MAE when the recent week is an isolated zero/spike or when seasonal
onset matters. The distance-weighted kernel gives more weight to dates closer
to the same week last year.

Control check: target_end_date=2024-11-23, last obs=2024-11-09 (lag=14d <= 60),
L=55, P=2023-11-24, seasonal rows: 2023-11-25 (178) and 2023-11-11 (88).
S = (exp(-1/14)*178 + exp(-13/14)*88) / (exp(-1/14) + exp(-13/14)) ≈ 151.2
forecast = 0.8*55 + 0.2*151.2 ≈ 74.2. Finite and nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for empty history
    if df.empty:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    # Compute lag: days between last observed date and target_end_date
    last_observed_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_observed_date).days

    if lag_days <= 60:
        # Short-lag: blend of last value and seasonal kernel
        L = float(df["admissions"].iloc[-1])

        # Seasonal reference point: same week last year
        P = target_end_date - pd.Timedelta(days=364)

        # Seasonal set: rows within 21 days of P
        date_diff = (df["date"] - P).abs()
        mask_seasonal = date_diff <= pd.Timedelta(days=21)

        if mask_seasonal.any():
            seasonal_df = df[mask_seasonal]
            # Compute weights: exp(-|date - P| in days / 14)
            diffs_days = (seasonal_df["date"] - P).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-diffs_days / 14.0)

            weight_sum = float(np.sum(weights))
            if weight_sum > 0 and np.isfinite(weight_sum):
                S = float(
                    np.sum(weights * seasonal_df["admissions"].values) / weight_sum
                )
            else:
                S = float(seasonal_df["admissions"].median())
        else:
            # No seasonal set: fallback hierarchy
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                S = float(df.loc[mask_month_prev, "admissions"].median())
            else:
                mask_month = df["date"].dt.month == target_month
                if mask_month.any():
                    S = float(df.loc[mask_month, "admissions"].median())
                else:
                    S = float(df["admissions"].median())

        forecast = 0.8 * L + 0.2 * S
    else:
        # Long-lag: annual analogue with fallback hierarchy (unchanged from parent)
        target_minus_1yr = target_end_date - pd.Timedelta(days=364)
        date_diff = (df["date"] - target_minus_1yr).abs()

        forecast = None

        # Step 1: closest within ±14 days
        mask_14 = date_diff <= pd.Timedelta(days=14)
        if mask_14.any():
            candidates = df[mask_14].copy()
            candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
            closest = candidates.loc[candidates["diff"].idxmin()]
            forecast = float(closest["admissions"])

        # Step 2: closest within ±28 days
        if forecast is None:
            mask_28 = date_diff <= pd.Timedelta(days=28)
            if mask_28.any():
                candidates = df[mask_28].copy()
                candidates["diff"] = (candidates["date"] - target_minus_1yr).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

        # Step 3: median of same calendar month in the previous year
        if forecast is None:
            target_month = target_end_date.month
            prev_year = target_end_date.year - 1
            mask_month_prev = (df["date"].dt.month == target_month) & (
                df["date"].dt.year == prev_year
            )
            if mask_month_prev.any():
                forecast = float(df.loc[mask_month_prev, "admissions"].median())

        # Step 4: median of same calendar month (any year)
        if forecast is None:
            mask_month = df["date"].dt.month == target_end_date.month
            if mask_month.any():
                forecast = float(df.loc[mask_month, "admissions"].median())

        # Step 5: median of all observations
        if forecast is None:
            forecast = float(df["admissions"].median())

    # Ensure nonnegative and finite
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
