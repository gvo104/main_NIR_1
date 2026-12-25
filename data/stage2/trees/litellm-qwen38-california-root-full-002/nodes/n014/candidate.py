#!/usr/bin/env python3
"""
Seasonal ratio scaling for short-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days):
  a) Compute last_year_target = target_end_date - 364 days
     and last_year_current = last_date - 364 days.
  b) Find the history row closest to last_year_target (within 21 days) → ly_target_val.
  c) Find the history row closest to last_year_current (within 21 days) → ly_current_val.
  d) If both found and ly_current_val > 0: ratio = ly_target_val / ly_current_val;
     seasonal_fc = last_admissions * ratio.
  e) trend_fc = last_admissions + 0.3*(last_admissions - prev_admissions)
     (fallback to last_admissions if <2 rows).
  f) forecast = 0.6 * seasonal_fc + 0.4 * trend_fc.
  g) If either last-year row not found within 21 days or ly_current_val == 0:
     forecast = trend_fc.
- Long-lag (gap > 28 days): Use the annual analogue (target_end_date - 364 days)
  as the forecast, finding the closest history row within 14 days.
  Fallbacks: median of last 4 observations, then single last observation.

Applicability: Works across all 35 rolling origins where the last observation
can be up to 203 days before the target date. The seasonal ratio captures the
multiplicative shape of the flu season's week-to-week progression, scaling the
current level by the ratio of last year's target-week to last year's current-week.
This captures seasonal acceleration that the fixed-beta trend misses.

Control check: With last=142 (2024-11-09), prev=89 (2024-11-02),
gap=14 days, ly_target=459 (2023-11-25), ly_current=231 (2023-11-11):
  ratio = 459/231 ≈ 1.987
  seasonal_fc = 142 * 1.987 ≈ 282.1
  trend_fc = 142 + 0.3*(142-89) = 157.9
  forecast = 0.6*282.1 + 0.4*157.9 ≈ 232.4
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, target_date, max_days=21):
    """Find the admissions value in df closest to target_date within max_days.

    Returns None if no row is within max_days of target_date.
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_idx = date_diffs.idxmin()
    min_diff = date_diffs.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df.loc[min_diff_idx, "admissions"])
    return None


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: seasonal ratio + trend blend

        # Compute trend component
        if len(df) >= 2:
            prev_admissions = float(df["admissions"].iloc[-2])
            trend_fc = last_admissions + 0.3 * (last_admissions - prev_admissions)
        else:
            trend_fc = last_admissions

        # Compute seasonal ratio component
        last_year_target = target_end_date - pd.Timedelta(days=364)
        last_year_current = last_date - pd.Timedelta(days=364)

        ly_target_val = find_closest_value(df, last_year_target, max_days=21)
        ly_current_val = find_closest_value(df, last_year_current, max_days=21)

        if (
            ly_target_val is not None
            and ly_current_val is not None
            and ly_current_val > 0
        ):
            ratio = ly_target_val / ly_current_val
            seasonal_fc = last_admissions * ratio
            forecast = 0.6 * seasonal_fc + 0.4 * trend_fc
        else:
            # Fallback: either last-year row not found or zero denominator
            forecast = trend_fc
    else:
        # Long-lag: annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diffs.idxmin()
        min_diff = date_diffs.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df.loc[min_diff_idx, "admissions"])
        else:
            # Fallback: median of last 4 observations
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
