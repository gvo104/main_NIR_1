

```python
"""
Short-lag linear trend extrapolation with long-lag seasonal scaling.

Mechanism:
- Short-lag (target_lag_days <= 105): Fit OLS y = a + b*x on the last min(6, len)
  rows where x is the 0-indexed week offset from the first row in the window.
  Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
  This captures the strong positive momentum during seasonal onset, which the
  flat latest-observation baseline systematically underestimates.
- Long-lag (target_lag_days > 105): Use the parent's seasonal scaling approach:
  find the 52-week prior value for target_end_date, scale by a damped ratio
  of latest observation to prior-year same-date value.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute target_lag_days = (target_end_date - latest_date).days.
5. If target_lag_days <= 105:
   a. Take last min(6, len(df)) rows sorted by date.
   b. Fit OLS y = a + b*x where x is 0-indexed week offset.
   c. Extrapolate to x = (target_end_date - first_of_window_date).days / 7.
   d. prediction = a + b * x_extrap.
   e. Fallback: if fewer than 2 rows, use latest_val.
   f. Clip to >= 0.
6. If target_lag_days > 105:
   a. Compute seasonal_val (52-week anchor).
   b. Compute prior_val at latest_date - 52 weeks.
   c. ratio = latest_val / prior_val (or 1 if unavailable).
   d. factor = 1 + 0.5 * clamp(ratio - 1, -1, 1).
   e. prediction = seasonal_val * factor.
7. Clip to >= 0 and write prediction.json.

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
            # Long-lag branch: seasonal scaling (from parent)
            anchor_date = target_end_date - timedelta(weeks=52)
            seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

            if seasonal_val is None:
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                win = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not win.empty:
                    seasonal_val = float(win["admissions"].median())
                else:
                    seasonal_val = latest_val

            prior_date = latest_date - timedelta(weeks=52)
            prior_val = find_value_near_date(df, prior_date, max_days=7)

            if prior_val is not None and np.isfinite(prior_val) and prior_val > 0:
                ratio = latest_val / prior_val
            else:
                ratio = 1.0

            factor = 1.0 + 0.5 * min(1.0, max(-1.0, ratio - 1.0))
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
```