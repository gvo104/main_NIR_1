"""
Smoothed Multiplicative Seasonal Ratio for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date. Read history.csv, parse dates, sort ascending.
  2. If history is empty, write prediction 0.
  3. Compute last_observed_date and last_observed_value from the final row.
  4. Compute target_last_year = target_end_date - 364 days. Find all rows in history
     with date within ±7 days of target_last_year. If any exist, seasonal_target = mean
     of their admissions. If none, seasonal_target = None.
  5. Compute recent_last_year = last_observed_date - 364 days. Find all rows in history
     with date within ±7 days of recent_last_year. If any exist, seasonal_recent = mean
     of their admissions. If none, seasonal_recent = None.
  6. If seasonal_target is not None AND seasonal_recent is not None AND seasonal_recent > 0:
       forecast = last_observed_value * (seasonal_target / seasonal_recent)
  7. Elif seasonal_target is not None: forecast = seasonal_target.
  8. Else: forecast = last_observed_value.
  9. Clamp forecast to max(0, forecast). Ensure finite. Write to ./working/prediction.json.

Rationale:
  Averaging seasonal reference values over a ±7-day window (up to 3 weeks) reduces
  single-week noise in both the ratio denominator and numerator, producing a more
  stable multiplicative forecast. When a neighboring week last year had an outlier
  (spike or dip), the point ratio is distorted but the smoothed ratio is robust.

  Deviation from parent: The parent uses a single closest point for seasonal references
  and switches between additive (short lag) and multiplicative (long lag) forms.
  This implementation always uses the multiplicative form with smoothed (mean) seasonal
  references, which is simpler and more robust to single-week anomalies.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_last_year = 2024-11-16 - 364 = 2023-11-18
  recent_last_year = 2024-04-27 - 364 = 2023-04-29
  seasonal_target = mean of admissions for dates in [2023-11-11, 2023-11-25]
  seasonal_recent = mean of admissions for dates in [2023-04-22, 2023-05-06]
  Since seasonal_recent ≈ 110 > 0 and seasonal_target > 0:
    forecast = 150 * (seasonal_target / seasonal_recent)
  This should be > 373 since this year's spring level (150) exceeds last year's
  spring level (~110), making the ratio > 1.
"""

import json
import math
import os

import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_observed_date = df.iloc[-1]["date"]
        last_observed_value = float(df.iloc[-1]["admissions"])

        # Step 4: Find seasonal_target (mean of admissions within ±7 days of target_last_year)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        mask_target = (df["date"] >= target_last_year - pd.Timedelta(days=7)) & (
            df["date"] <= target_last_year + pd.Timedelta(days=7)
        )
        if mask_target.any():
            seasonal_target = float(df.loc[mask_target, "admissions"].mean())
        else:
            seasonal_target = None

        # Step 5: Find seasonal_recent (mean of admissions within ±7 days of recent_last_year)
        recent_last_year = last_observed_date - pd.Timedelta(days=364)
        mask_recent = (df["date"] >= recent_last_year - pd.Timedelta(days=7)) & (
            df["date"] <= recent_last_year + pd.Timedelta(days=7)
        )
        if mask_recent.any():
            seasonal_recent = float(df.loc[mask_recent, "admissions"].mean())
        else:
            seasonal_recent = None

        # Steps 6-8: Determine forecast
        if (
            seasonal_target is not None
            and seasonal_recent is not None
            and seasonal_recent > 0
        ):
            prediction = last_observed_value * (seasonal_target / seasonal_recent)
        elif seasonal_target is not None:
            prediction = seasonal_target
        else:
            prediction = last_observed_value

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
