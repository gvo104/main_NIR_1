"""
Ratio-to-seasonal multiplicative adjustment for weekly US influenza hospital admissions.

Mechanism:
- Short-lag branch (gap_days <= 28):
  (a) Find the observation in history closest to the prior year's Saturday of the target
      ISO week (within 21 days). Call its value v_target_ly.
  (b) Find the observation in history closest to the prior year's Saturday of the last
      observation's ISO week (within 21 days). Call its value v_same_ly.
  (c) If both found and v_same_ly > 0: forecast = v_target_ly * (last_val / v_same_ly).
      This scales the prior year's target-week level by the recent year-over-year ratio,
      capturing both seasonal position and current-season intensity shift.
  (d) Fallback if either not found or v_same_ly == 0: damped linear trend from last 3
      observations (slope = (last - first)/weeks_span, forecast = last + 0.5*slope*horizon_weeks).

- Long-lag branch (gap_days > 28):
  Recency-weighted multi-year seasonal average (up to 3 prior years, weight 0.7^i,
  21-day tolerance for week matching). Fallback to last observation if no years found.

- Final safety: clamp to [0, inf).

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def get_saturday_of_iso_week(iso_year, iso_week):
    """Compute the Saturday of the given ISO week in the given ISO year."""
    jan4 = pd.Timestamp(year=iso_year, month=1, day=4)
    monday_week1 = jan4 - pd.Timedelta(days=jan4.dayofweek)
    saturday = monday_week1 + pd.Timedelta(weeks=iso_week - 1, days=5)
    return saturday


def find_closest_obs(df, target_date, tolerance_days=21):
    """Find the observation in df closest to target_date within tolerance_days. Returns value or None."""
    if df.empty:
        return None
    date_diffs = (df["date"] - target_date).abs()
    min_diff = date_diffs.min()
    if min_diff <= pd.Timedelta(days=tolerance_days):
        closest_idx = date_diffs.idxmin()
        return float(df.loc[closest_idx, "admissions"])
    return None


def seasonal_fallback(df, target_end_date):
    """Recency-weighted multi-year seasonal average (up to 3 prior years)."""
    target_iso = target_end_date.isocalendar()
    tw = int(target_iso[1])
    ty = int(target_iso[0])

    years_found = []

    for Y in range(ty - 1, ty - 4, -1):
        saturday_target_week = get_saturday_of_iso_week(Y, tw)
        date_diffs = (df["date"] - saturday_target_week).abs()
        min_diff = date_diffs.min()
        if min_diff <= pd.Timedelta(days=21):
            closest_idx = date_diffs.idxmin()
            value_Y = float(df.loc[closest_idx, "admissions"])
            years_found.append((Y, value_Y))

    if not years_found:
        return float(df["admissions"].iloc[-1])

    values = np.array([v for _, v in years_found], dtype=np.float64)
    weights = np.array([0.7**i for i in range(len(years_found))], dtype=np.float64)

    return float(np.sum(weights * values) / np.sum(weights))


def damped_linear_trend(df, target_end_date):
    """Damped linear trend from last 3 observations. Returns None on failure."""
    if len(df) < 3:
        return None

    last3 = df.tail(3)
    first_date = last3["date"].iloc[0]
    first_val = float(last3["admissions"].iloc[0])
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    weeks_span = (last_date - first_date).days / 7.0
    horizon_weeks = (target_end_date - last_date).days / 7.0

    if weeks_span > 0 and np.isfinite(weeks_span) and np.isfinite(horizon_weeks):
        slope = (last_val - first_val) / weeks_span
        if np.isfinite(slope):
            forecast = last_val + 0.5 * slope * horizon_weeks
            if np.isfinite(forecast) and forecast >= 0:
                return float(forecast)

    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task.get("issue_date", task["target_end_date"]))

    # Read and filter history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only observations published by issue_date and before target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28 and len(df) >= 3:
            # Short-lag branch: ratio-to-seasonal multiplicative adjustment
            target_iso = target_end_date.isocalendar()
            target_week = int(target_iso[1])
            target_year = int(target_iso[0])

            last_iso = last_date.isocalendar()
            last_week = int(last_iso[1])
            last_year = int(last_iso[0])

            # (a) Prior year's Saturday of target ISO week
            saturday_target_ly = get_saturday_of_iso_week(target_year - 1, target_week)
            v_target_ly = find_closest_obs(df, saturday_target_ly, tolerance_days=21)

            # (b) Prior year's Saturday of last observation's ISO week
            saturday_last_ly = get_saturday_of_iso_week(last_year - 1, last_week)
            v_same_ly = find_closest_obs(df, saturday_last_ly, tolerance_days=21)

            # (c) Apply ratio if both found and denominator positive
            if v_target_ly is not None and v_same_ly is not None and v_same_ly > 0:
                forecast = v_target_ly * (last_val / v_same_ly)
            else:
                # (d) Fallback: damped linear trend
                lt = damped_linear_trend(df, target_end_date)
                forecast = (
                    lt if lt is not None else seasonal_fallback(df, target_end_date)
                )
        else:
            # Long-lag branch: seasonal fallback
            forecast = seasonal_fallback(df, target_end_date)

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
