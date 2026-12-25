"""
Long-lag seasonal-kernel interpolation for weekly NY influenza hospital admissions.

Mechanism:
- Read task.json and history.csv, sort by date.
- Compute lag_days = (target_end_date - last_observed_date).days.
- If lag_days <= 60: forecast = last observed admissions value (persistence).
- If lag_days > 60: compute P = target_end_date - 364 days.
  - Seasonal set = rows with |date - P| <= 49 days.
  - If nonempty: forecast = weighted mean with w = exp(-|date - P| / 14).
  - If weight sum is zero or not finite: use unweighted mean of seasonal set.
  - If seasonal set is empty: fall back to parent long-lag hierarchy:
    1. Closest within 14d of P
    2. Closest within 28d of P
    3. Median same month previous year
    4. Median same month any year
    5. Median all
- Clip to max(0.0, finite value) and write prediction.json.

Rationale: For long lags (161-203 days), the parent's hard nearest previous-year
week can repeat the same value for nearby target dates and ignores the smooth
seasonal curve. A distance-weighted kernel over previous-year rows within 49 days
of target-364 makes the forecast depend on the exact target date, expected to
reduce repeated forecasts and lower MAE on the 7 long-lag origins.

Control check: target_end_date=2024-11-16, last obs=2024-04-27 (lag=203>60),
P=2023-11-18, 2023-11-18=123 is 0 days from P (within 49d window),
2024-04-27=163 is ~160 days from P (outside window, not used).
Forecast = 123.0 (finite, nonnegative).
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
        # Short-lag: persistence (last observed value)
        forecast = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: seasonal kernel interpolation
        P = target_end_date - pd.Timedelta(days=364)
        date_diff = (df["date"] - P).abs()

        # Seasonal set: rows within 49 days of P
        mask_seasonal = date_diff <= pd.Timedelta(days=49)
        seasonal = df[mask_seasonal].copy()

        if not seasonal.empty:
            # Weighted mean with exponential kernel: w = exp(-|date - P| / 14)
            diffs_days = (seasonal["date"] - P).abs().dt.total_seconds() / 86400.0
            weights = np.exp(-diffs_days / 14.0)

            weight_sum = weights.sum()
            if weight_sum > 0 and np.isfinite(weight_sum):
                forecast = float(
                    np.average(seasonal["admissions"].values, weights=weights)
                )
            else:
                # Fallback: unweighted mean if weights degenerate
                forecast = float(seasonal["admissions"].mean())
        else:
            # No seasonal rows within 49 days: fallback to parent hierarchy
            forecast = None

            # Step 1: closest within ±14 days of P
            mask_14 = date_diff <= pd.Timedelta(days=14)
            if mask_14.any():
                candidates = df[mask_14].copy()
                candidates["diff"] = (candidates["date"] - P).abs()
                closest = candidates.loc[candidates["diff"].idxmin()]
                forecast = float(closest["admissions"])

            # Step 2: closest within ±28 days of P
            if forecast is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    candidates = df[mask_28].copy()
                    candidates["diff"] = (candidates["date"] - P).abs()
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
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
