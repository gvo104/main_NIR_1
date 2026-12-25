#!/usr/bin/env python3
"""
Multi-Year Seasonal Ratio for Short Lag + Peak-Ratio Scaled Seasonal Analogue for Long Lag
forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days): Multi-year seasonal ratio.
  For each offset in [364, 728, 1092]:
    - seasonal_target_date = target_end_date - offset
    - seasonal_last_date = last_obs_date - offset
    - Find nearest observation within 14-day tolerance for each.
    - If both found and seasonal_last > 0, compute ratio = seasonal_target / seasonal_last.
  Mean all valid ratios. forecast = last_obs * mean_ratio.
  Fallback: if no valid ratios, forecast = last_obs.
- Medium lag (22-60 days): forecast = mean(last 3) * (seasonal_target / seasonal_last)
  using single-year 364-day offset, falling back to mean(last 3) if unavailable.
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
  e. Fallback 1: if last_season_peak is 0 or not found, use multi-year mean.
  f. Fallback 2: if no seasonal values found at all, use mean of last 3 observations.
- All forecasts clipped to nonnegative and checked for finiteness.

Deviation from parent: The short-lag branch now averages seasonal ratios across
multiple years (364, 728, 1092-day offsets) instead of using only the single
364-day ratio. This reduces variance in the ratio estimate when 2+ years of
history are available, providing a more stable forecast when a single year's
pattern is atypical. Medium and long lag logic unchanged from parent.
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
        # Short and medium lag
        if gap_days <= 21:
            # Short lag: Multi-Year Seasonal Ratio
            last_obs = float(df["admissions"].iloc[-1])
            ratios = []
            for offset in [364, 728, 1092]:
                seasonal_target_date = target_end_date - pd.Timedelta(days=offset)
                seasonal_last_date = last_date - pd.Timedelta(days=offset)

                seasonal_target_val = find_seasonal_analogue(df, seasonal_target_date)
                seasonal_last_val = find_seasonal_analogue(df, seasonal_last_date)

                if (
                    seasonal_target_val is not None
                    and seasonal_last_val is not None
                    and seasonal_last_val > 0
                ):
                    ratio = seasonal_target_val / seasonal_last_val
                    ratios.append(ratio)

            if len(ratios) > 0:
                mean_ratio = float(np.mean(ratios))
                forecast = last_obs * mean_ratio
            else:
                # Fallback: no valid ratios
                forecast = last_obs
        else:
            # Medium lag (22-60 days): single-year ratio (parent logic unchanged)
            seasonal_target_date = target_end_date - pd.Timedelta(days=364)
            seasonal_last_date = last_date - pd.Timedelta(days=364)

            seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
            seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

            seasonal_usable = (
                seasonal_analogue_target is not None
                and seasonal_analogue_last is not None
                and seasonal_analogue_last > 0
            )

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
