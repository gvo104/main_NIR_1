#!/usr/bin/env python3
"""
Peak-Ratio Scaled Seasonal Analogue for Long Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): forecast = last_obs * (seasonal_target / seasonal_last),
  falling back to last_obs if seasonal data is unavailable or denominator is zero.
- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last),
  falling back to mean(last 3) if seasonal data is unavailable or denominator is zero.
- Long lag (> 60 days):
  a. Define current season: from the most recent October 1 on or before the last
     observation date through the last observation date.
     Compute this_season_peak = max admissions in current season.
  b. Define previous season: from the prior October 1 through the prior May 31.
     Compute last_season_peak = max admissions in previous season.
  c. seasonal_target_date = target_end_date - 364 days.
     Find seasonal_target_value via nearest observation within 14-day tolerance.
  d. If last_season_peak > 0 and seasonal_target_value is not None:
     forecast = seasonal_target_value * (this_season_peak / last_season_peak)
  e. Fallback 1: if last_season_peak is 0 or not found (no previous season data),
     use multi-year mean: for offsets [364, 728, 1092], find nearest observation
     to target_end_date - offset within 14-day tolerance, take mean of found values.
  f. Fallback 2: if no seasonal values found at all, use mean of last 3 observations.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: Covers all gap regimes from 14 to 203+ days. The peak-ratio scaling
for long lag captures inter-season epidemic magnitude differences, which is the
dominant factor at 161-203 day horizons where the current season's intensity
may differ substantially from last year's.

Deviation from parent: The parent used a simple multi-year mean for long lag.
This implementation scales last year's target-week value by the ratio of this
season's peak to last season's peak, which better reflects overall season intensity.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Returns None if no observation within tolerance_days of target_date."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    idx = diffs.idxmin()
    return float(df["admissions"].iloc[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Long lag: Peak-Ratio Scaled Seasonal Analogue
        # Step a: Define current season
        # Most recent October 1 on or before last_date
        year = last_date.year
        oct1 = pd.Timestamp(year=year, month=10, day=1)
        if last_date < oct1:
            oct1 = pd.Timestamp(year=year - 1, month=10, day=1)

        # Current season: from oct1 through last_date
        current_season_mask = (df["date"] >= oct1) & (df["date"] <= last_date)
        current_season = df[current_season_mask]

        if len(current_season) > 0:
            this_season_peak = float(current_season["admissions"].max())
        else:
            this_season_peak = 0.0

        # Step b: Define previous season
        # Prior October 1 through prior May 31
        prev_season_start = oct1 - pd.DateOffset(years=1)
        prev_season_end = pd.Timestamp(year=oct1.year, month=5, day=31)

        prev_season_mask = (df["date"] >= prev_season_start) & (
            df["date"] <= prev_season_end
        )
        prev_season = df[prev_season_mask]

        if len(prev_season) > 0:
            last_season_peak = float(prev_season["admissions"].max())
        else:
            last_season_peak = 0.0

        # Step c: Find seasonal target value
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target_value = find_seasonal_analogue(df, seasonal_target_date)

        # Step d: Main mechanism
        if last_season_peak > 0 and seasonal_target_value is not None:
            forecast = seasonal_target_value * (this_season_peak / last_season_peak)
        else:
            # Fallback 1: Multi-year mean
            values = []
            for offset in [364, 728, 1092]:
                seasonal_date = target_end_date - pd.Timedelta(days=offset)
                val = find_seasonal_analogue(df, seasonal_date)
                if val is not None:
                    values.append(val)
            if len(values) > 0:
                forecast = float(np.mean(values))
            else:
                # Fallback 2: Mean of last 3 observations
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())
    else:
        # Short and medium lag: seasonal ratio adjustment (parent logic unchanged)
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        if gap_days <= 21:
            last_obs = float(df["admissions"].iloc[-1])
            if seasonal_usable:
                ratio = seasonal_analogue_target / seasonal_analogue_last
                forecast = last_obs * ratio
            else:
                forecast = last_obs
        else:  # 22 <= gap_days <= 60
            n = min(3, len(df))
            recent_mean = float(df["admissions"].iloc[-n:].mean())
            if seasonal_usable:
                ratio = seasonal_analogue_target / seasonal_analogue_last
                forecast = recent_mean * ratio
            else:
                forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
