"""
Short-lag prior-year growth ratio.

Mechanism: At short target lags (target_lag_days <= 105), the prior-year growth
between the latest released week and the 52-week target provides a released
seasonal signal that the parent's latest-value persistence discards. Applying
that capped growth rate to the current latest value should reduce
under-forecasting during seasonal ramps and lower MAE on the 28 short-lag
origins.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute latest_date and latest_val.
5. Compute target_lag_days = (target_end_date - latest_date).days.
6. If target_lag_days <= 105 (short-lag branch):
   a. Find seasonal_target at target_end_date - 52 weeks (exact or nearest within 7 days).
   b. Find prior_latest at latest_date - 52 weeks (exact or nearest within 7 days).
   c. If both exist and prior_latest > 0:
      ratio = seasonal_target / prior_latest, capped to [0.5, 2.0].
      prediction = latest_val * ratio.
   d. If prior_latest is missing or zero, or seasonal_target is missing:
      prediction = latest_val.
7. If target_lag_days > 105 (long-lag branch):
   a. Find seasonal_val at target_end_date - 52 weeks (exact or nearest 7 days),
      else median in [target-56w, target-48w], else latest_val.
   b. prediction = 0.7 * seasonal_val + 0.3 * latest_val if seasonal_val exists,
      else latest_val.
8. Clip to >= 0, replace nonfinite values, write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.

Control check (target_lag_days=14):
  latest_date=2024-11-09, latest_val=2516
  seasonal_target at 2023-11-25 -> 4387
  prior_latest at 2023-11-11 -> 2776
  ratio = 4387/2776 ≈ 1.5803 (within [0.5, 2.0])
  prediction = 2516 * 1.5803 ≈ 3976.1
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

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 105:
            # Short-lag branch: prior-year growth ratio
            seasonal_target_date = target_end_date - timedelta(weeks=52)
            prior_latest_date = latest_date - timedelta(weeks=52)

            seasonal_target = find_value_near_date(df, seasonal_target_date, max_days=7)
            prior_latest = find_value_near_date(df, prior_latest_date, max_days=7)

            if (
                seasonal_target is not None
                and prior_latest is not None
                and prior_latest > 0
            ):
                ratio = seasonal_target / prior_latest
                # Cap ratio to [0.5, 2.0]
                ratio = max(0.5, min(2.0, ratio))
                prediction = latest_val * ratio
            else:
                # Fallback: use latest value
                prediction = latest_val
        else:
            # Long-lag branch: conservative blend
            anchor_date = target_end_date - timedelta(weeks=52)
            seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

            if seasonal_val is None:
                # Median of rows between target - 56 weeks and target - 48 weeks
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not window.empty:
                    seasonal_val = float(window["admissions"].median())
                else:
                    seasonal_val = None

            if seasonal_val is not None:
                prediction = 0.7 * seasonal_val + 0.3 * latest_val
            else:
                prediction = latest_val

    # Ensure finite and nonnegative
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
