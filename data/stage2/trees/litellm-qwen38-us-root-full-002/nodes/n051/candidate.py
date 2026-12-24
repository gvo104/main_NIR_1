"""
Long-lag peak-ratio seasonal scaling.

Mechanism:
- Short-lag (target_lag_days <= 105): OLS linear trend extrapolation on the
  last min(6, len) rows. Captures strong positive momentum during seasonal onset.
- Long-lag (target_lag_days > 105):
  1. Find 52-week anchor (seasonal_val) for target_end_date.
  2. Compute current_peak = max admissions in [latest_date - 26 weeks, latest_date].
  3. Compute prior_peak = max admissions in [latest_date - 78 weeks, latest_date - 52 weeks].
  4. ratio = current_peak / prior_peak (or 1.0 if prior unavailable or prior_peak <= 0).
  5. factor = 1.0 + 0.5 * clamp(ratio - 1.0, -1.0, 1.0).
  6. prediction = seasonal_val * factor.

This is more robust than the parent's point-in-time ratio because it uses
full seasonal peaks rather than values at a specific phase of the seasonal curve.
During the declining tail, the point-in-time ratio conflates seasonal phase
with true intensity difference. Peak-to-peak comparison is phase-invariant.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def find_value_near_date(df, target_date, max_days=7):
    """Find admissions value at exact date or nearest within max_days."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= max_days]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 105:
            # Short-lag branch: OLS linear trend extrapolation
            n_window = min(6, len(df))
            window = df.tail(n_window).reset_index(drop=True)

            if len(window) < 2:
                prediction = latest_val
            else:
                # x is 0-indexed week offset from first of these rows
                x = np.arange(len(window), dtype=float)
                y = window["admissions"].values.astype(float)

                # OLS: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                ss_xx = np.sum((x - x_mean) ** 2)
                ss_xy = np.sum((x - x_mean) * (y - y_mean))

                if ss_xx > 0:
                    b = ss_xy / ss_xx
                    a = y_mean - b * x_mean
                else:
                    a = y_mean
                    b = 0.0

                # Extrapolate to target
                first_of_window_date = window["date"].iloc[0]
                x_extrap = (target_end_date - first_of_window_date).days / 7.0

                prediction = a + b * x_extrap

            # Clip to nonnegative
            prediction = max(0.0, float(prediction))
        else:
            # Long-lag branch: peak-ratio seasonal scaling
            # (a) Find 52-week anchor for target_end_date
            anchor_date = target_end_date - timedelta(weeks=52)
            seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

            if seasonal_val is None:
                # Fallback: median of observations between target_end_date - 56 weeks and target_end_date - 48 weeks
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                win = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not win.empty:
                    seasonal_val = float(win["admissions"].median())
                else:
                    seasonal_val = latest_val

            # (b) Current season window: [latest_date - 26*7 days, latest_date]
            current_window_start = latest_date - timedelta(weeks=26)
            current_window_end = latest_date
            current_win = df[
                (df["date"] >= current_window_start)
                & (df["date"] <= current_window_end)
            ]

            if current_win.empty:
                current_peak = latest_val
            else:
                current_peak = float(current_win["admissions"].max())

            # (c) Prior season window: [latest_date - 26*7 - 52*7, latest_date - 52*7]
            prior_window_start = latest_date - timedelta(weeks=26 + 52)
            prior_window_end = latest_date - timedelta(weeks=52)
            prior_win = df[
                (df["date"] >= prior_window_start) & (df["date"] <= prior_window_end)
            ]

            # (d) Compute ratio
            if prior_win.empty or float(prior_win["admissions"].max()) <= 0:
                ratio = 1.0
            else:
                prior_peak = float(prior_win["admissions"].max())
                ratio = current_peak / prior_peak

            # (e) Damped factor
            factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0))

            # (f) Prediction
            prediction = seasonal_val * factor

            prediction = max(0.0, float(prediction))

    # Ensure finite
    if not np.isfinite(prediction):
        if not df.empty:
            prediction = float(df.loc[df["date"].idxmax(), "admissions"])
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
