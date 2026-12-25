#!/usr/bin/env python3
"""
Prior-year seasonal ratio for short-lag forecasting of weekly US influenza hospital admissions.

Mechanism:
- Read history.csv and task.json; sort by date.
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n == 0: prediction = 0. If n == 1: prediction = last value.
- If n >= 2 and w <= 4 (short-lag branch):
    (1) Determine ISO week of last_obs_date. For each prior calendar year in history
        (year < year of last_obs_date, most recent first), compute the Saturday of that
        ISO week. Find the closest history date within 7 days. Take the most recent
        such year with a valid (nonzero) match as 'prior_year'.
    (2) Compute ratio = last_obs_value / prior_year_same_week_value.
        Fallback: if no prior-year match found or value is 0, use parent's shrunken OLS.
    (3) Determine ISO week of target_end_date. Find the prior year's Saturday for
        that ISO week; find the closest history date within 7 days.
    (4) prediction = prior_year_target_value * ratio. Clip to >= 0.
        If the prior-year target-week match is not found, fall back to shrunken OLS.
- If n >= 2 and w > 4 (long-lag branch):
    Multi-year same-week average (unchanged from parent).
- Write finite JSON to ./working/prediction.json.

Deviation from parent: The short-lag branch replaces shrunken OLS with a prior-year
seasonal ratio approach. The ratio of current observation to prior-year same-week value
captures interannual intensity changes, and scaling the prior year's target-week value
by this ratio incorporates both seasonal shape and current-year severity.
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


def shrunken_ols_fallback(df, target_end_date, last_obs_date):
    """Parent's shrunken OLS: midpoint between last value and OLS trend prediction."""
    n = len(df)
    w = (target_end_date - last_obs_date).days / 7.0
    m = min(6, n)
    y = df["admissions"].iloc[-m:].values.astype(float)
    x = np.arange(m, dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    ss_xx = np.sum((x - x_mean) ** 2)
    ss_xy = np.sum((x - x_mean) * (y - y_mean))

    if ss_xx == 0:
        trend_pred = y[-1]
    else:
        b = ss_xy / ss_xx
        a = y_mean - b * x_mean
        x_target = (m - 1) + w
        trend_pred = a + b * x_target

    last_val = float(y[-1])
    prediction = 0.5 * last_val + 0.5 * trend_pred
    return max(0.0, prediction)


def find_closest_in_history(df, target_ts, max_days=7):
    """Find the closest date in df to target_ts within max_days. Returns (index, value) or (None, None)."""
    diffs = (df["date"] - target_ts).abs()
    min_diff = diffs.min()
    if min_diff <= pd.Timedelta(days=max_days):
        idx = diffs.idxmin()
        return idx, float(df["admissions"].iloc[idx])
    return None, None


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
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Short-lag branch: prior-year seasonal ratio
            last_iso = last_obs_date.isocalendar()
            last_week = last_iso[1]  # ISO week number
            current_year = last_obs_date.year

            # Step 1: Find prior year's same-week value (most recent prior year with valid match)
            prior_year_val = None
            prior_year = None
            years_in_history = sorted(df["date"].dt.year.unique())

            for year in sorted(
                [y for y in years_in_history if y < current_year], reverse=True
            ):
                candidate = saturday_of_iso_week(int(year), last_week)
                candidate_ts = pd.Timestamp(candidate)
                idx, val = find_closest_in_history(df, candidate_ts, max_days=7)
                if idx is not None and val > 0:
                    prior_year_val = val
                    prior_year = year
                    break

            if prior_year_val is None:
                # Fallback to shrunken OLS
                prediction = shrunken_ols_fallback(df, target_end_date, last_obs_date)
            else:
                # Step 2: Compute ratio
                last_val = float(df["admissions"].iloc[-1])
                ratio = last_val / prior_year_val

                # Step 3: Find prior year's target-week value
                target_iso = target_end_date.isocalendar()
                target_week = target_iso[1]

                candidate = saturday_of_iso_week(int(prior_year), target_week)
                candidate_ts = pd.Timestamp(candidate)
                idx, val = find_closest_in_history(df, candidate_ts, max_days=7)

                if idx is None:
                    # Fallback to shrunken OLS
                    prediction = shrunken_ols_fallback(
                        df, target_end_date, last_obs_date
                    )
                else:
                    # Step 4: prediction = prior_year_target_value * ratio
                    prediction = val * ratio
                    prediction = max(0.0, prediction)

        else:
            # Long-lag branch: multi-year same-week average
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]

            years = sorted(df["date"].dt.year.unique())

            values = []
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    values.append(float(df["admissions"].iloc[idx]))

            if len(values) >= 1:
                prediction = float(np.mean(values))
            else:
                prediction = float(df["admissions"].median())

            prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
