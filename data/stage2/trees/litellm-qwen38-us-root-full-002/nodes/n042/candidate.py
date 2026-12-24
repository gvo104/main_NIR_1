#!/usr/bin/env python3
"""
Seasonal ratio adjustment for short lag, latest-season analogue for long lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag):
  1. Get ISO week number of last_obs_date and ISO week number of target_end_date.
  2. For the previous calendar year (last_obs_date.year - 1), compute the Saturday
     of each of those ISO weeks.
  3. Find the closest history row to each Saturday (within 7 days).
  4. If both found and denominator > 0: ratio = prev_year_target_week_val / prev_year_last_week_val
     prediction = last_val * ratio
  5. Fallback: if either previous-year value not found or denominator is zero, use persistence.
- If w > 4 (long lag): latest-season analogue (most recent year with matching ISO week).
- Clip to >= 0. Write finite JSON to ./working/prediction.json.

Deviation from parent:
- Short lag branch now uses seasonal ratio from the previous year instead of pure persistence.
  This exploits the seasonal shape (e.g., week 47 is typically ~1.58x week 45 during flu
  onset) to improve forecasts during seasonal transitions where the target week is at a
  different intensity than the last observed week.
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def find_closest_value(df, target_ts, max_days=7):
    """Find the admissions value closest to target_ts within max_days. Return None if not found."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return float(df["admissions"].iloc[idx])
    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short lag: seasonal ratio adjustment from previous year
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number of last observed date

            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number of target

            prev_year = int(last_obs_date.year) - 1

            # Compute the Saturday of each ISO week in the previous year
            sat_last_week = saturday_of_iso_week(prev_year, last_week)
            sat_target_week = saturday_of_iso_week(prev_year, target_week)

            prev_last_val = find_closest_value(df, pd.Timestamp(sat_last_week))
            prev_target_val = find_closest_value(df, pd.Timestamp(sat_target_week))

            if (
                prev_last_val is not None
                and prev_target_val is not None
                and prev_last_val > 0
            ):
                ratio = prev_target_val / prev_last_val
                prediction = last_val * ratio
            else:
                # Fallback: persistence when previous-year data unavailable
                prediction = last_val
        else:
            # Long lag: latest-season analogue
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            years = sorted(df["date"].dt.year.unique(), reverse=True)

            prediction = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    prediction = float(df["admissions"].iloc[idx])
                    break

            if prediction is None:
                # Fallback: median of admissions in the same calendar month
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    prediction = float(same_month["admissions"].median())
                else:
                    prediction = float(df["admissions"].median())

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
