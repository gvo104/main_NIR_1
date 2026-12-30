"""
Season Intensity Scaling for Long-Lag forecast for weekly Texas influenza hospital admissions.

Mechanism:
  1. Read task.json for target_end_date. Read history.csv, sort by date.
  2. Compute target_lag_days = (target_end_date - last_observed_date).days.
  3. Compute target_last_year = target_end_date - 364 days; find admissions near that date (±7 days) → seasonal_target.
  4. If seasonal_target is None: forecast = last_observed_value (or 0 if empty).
  5. If target_lag_days <= 42: use the parent's multiplicative ratio logic
     (last_obs * seasonal_target / seasonal_recent, fallback to seasonal_target).
  6. If target_lag_days > 42 (long-lag branch): assign each row a flu_year = year if month>=10
     else year-1. Identify the two most recent flu years present in the data. Compute
     peak_current = max admissions in the most recent flu year; peak_prev = max admissions
     in the prior flu year. If peak_prev > 0: forecast = seasonal_target * (peak_current / peak_prev).
     Else: forecast = seasonal_target.
  7. Clamp to max(0, forecast), ensure finite.
  Fallbacks: if either season's rows are missing (no rows in that flu year), fall back to
  seasonal_target. If peak_prev = 0, fall back to seasonal_target.

Rationale:
  For long-lag origins (161-203 days), the parent uses pure seasonal naive (last year's
  same-week value). Scaling that value by the ratio of the current season's peak to the
  previous season's peak captures the year-over-year intensity shift, reducing systematic
  bias when one season is markedly stronger or weaker than the other.

Control input trace:
  target_end_date = 2024-11-16
  last_observed_date = 2024-04-27, last_observed_value = 150
  target_lag_days = 203
  target_last_year = 2024-11-16 - 364 = 2023-11-18, seasonal_target = 373
  Since 203 > 42, long-lag branch:
    Flu year assignment: month >= 10 → same year, else year-1
    Data spans 2022-10-01 to 2024-04-27
    Flu year 2022: Oct 2022 – Sep 2023
    Flu year 2023: Oct 2023 – Apr 2024 (partial)
    Two most recent flu years: 2023 and 2022
    peak_current = max admissions in flu year 2023
    peak_prev = max admissions in flu year 2022
    forecast = 373 * (peak_current / peak_prev)
    Result is positive and finite.
"""

import json
import math
import os

import pandas as pd


def find_admissions_near_date(df, target_date, max_days=7):
    """Find admissions for a date matching exactly or within max_days. Returns None if not found."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    diff = (df["date"] - target_date).abs()
    mask_close = diff <= pd.Timedelta(days=max_days)
    if mask_close.any():
        idx_close = diff[mask_close].idxmin()
        return float(df.loc[idx_close, "admissions"])

    return None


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
        target_lag_days = (target_end_date - last_observed_date).days

        # Find seasonal_target (last year's value at target week)
        target_last_year = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_admissions_near_date(df, target_last_year)

        if seasonal_target is None:
            # Fallback: use last observed value
            prediction = last_observed_value
        elif target_lag_days <= 42:
            # Short-lag: parent's multiplicative seasonal ratio
            recent_last_year = last_observed_date - pd.Timedelta(days=364)
            seasonal_recent = find_admissions_near_date(df, recent_last_year)

            if seasonal_recent is not None and seasonal_recent > 0:
                prediction = last_observed_value * (seasonal_target / seasonal_recent)
            else:
                prediction = seasonal_target
        else:
            # Long-lag: season intensity scaling via peak ratio
            # Assign flu_year: year if month >= 10 else year - 1
            df_work = df.copy()
            df_work["flu_year"] = df_work["date"].apply(
                lambda d: d.year if d.month >= 10 else d.year - 1
            )

            # Get unique flu years present, sorted ascending
            flu_years = sorted(df_work["flu_year"].unique())

            if len(flu_years) >= 2:
                current_flu_year = flu_years[-1]
                prev_flu_year = flu_years[-2]

                peak_current = float(
                    df_work.loc[
                        df_work["flu_year"] == current_flu_year, "admissions"
                    ].max()
                )
                peak_prev = float(
                    df_work.loc[
                        df_work["flu_year"] == prev_flu_year, "admissions"
                    ].max()
                )

                if peak_prev > 0:
                    prediction = seasonal_target * (peak_current / peak_prev)
                else:
                    prediction = seasonal_target
            else:
                # Not enough flu years to compute ratio; fall back to seasonal naive
                prediction = seasonal_target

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
