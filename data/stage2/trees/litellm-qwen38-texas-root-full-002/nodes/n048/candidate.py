#!/usr/bin/env python3
"""
Short-lag ratio clipping for weekly Texas influenza hospital admissions forecasting.

Mechanism:
- If the target end date is within 28 days of the latest observation (short-lag):
  (1) Compute anchor_last = last_date - 365 days. Find the row in df whose
      date is closest to anchor_last within 7 days; call its value py_last.
  (2) Compute anchor_target = target_end_date - 365 days. Find the row in df
      whose date is closest to anchor_target within 7 days; call its value py_target.
  (3) If both py_last and py_target are found, py_last > 0, and last_value > 0:
      ratio = last_value / py_last
      ratio = clip(ratio, 0.5, 2.0)
      prediction = py_target * ratio
  (4) Fallback: if either prior-year observation is not found within 7 days,
      py_last == 0, or last_value == 0, use prediction = last_value (persistence).

- If the gap exceeds 28 days (long-lag):
  (1) Compute anchor_target = target_end_date - 365 days. Find the row in df
      whose date is closest to anchor_target within 7 days; call its value py_target.
  (2) Compute anchor_last = last_date - 365 days. Find the row in df whose
      date is closest to anchor_last within 7 days; call its value py_last.
  (3) If py_target is not None:
      - If py_last is not None and py_last > 0:
          prediction = py_target * (last_value / py_last)
      - Else (py_last is None or py_last == 0):
          prediction = py_target (fallback to raw prior-year)
  (4) If py_target is None:
      prediction = median of last min(12, len(df)) values.

- Output is clipped to be nonnegative.

Deviation from parent: The short-lag branch now clips the seasonal ratio
(last_value / py_last) to [0.5, 2.0] before scaling py_target. This prevents
extreme underforecasting when a single noisy low week or a late seasonal start
produces an unreasonably low ratio, while leaving moderate ratios unchanged.
"""

import json
import os
from datetime import datetime, timedelta

import pandas as pd


def find_nearest_value(df, anchor_date, max_days=7):
    """Find the admissions value from the row closest to anchor_date within max_days.
    Ties broken by earlier date. Returns None if no row within max_days."""
    if len(df) == 0:
        return None
    distances = (df["date"] - anchor_date).abs()
    min_dist = distances.min()
    if min_dist > timedelta(days=max_days):
        return None
    candidates = df[distances == min_dist]
    candidate = candidates.sort_values("date").iloc[0]
    return candidate["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows with date <= min(issue_date, target_end_date) when issue_date is present
    if "issue_date" in task:
        issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
        cutoff = min(issue_date, target_end_date)
    else:
        cutoff = target_end_date

    df = df[df["date"] <= cutoff].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = df["admissions"].iloc[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short-lag: seasonal ratio scaling with clipping
            anchor_last = last_date - timedelta(days=365)
            anchor_target = target_end_date - timedelta(days=365)

            py_last = find_nearest_value(df, anchor_last, max_days=7)
            py_target = find_nearest_value(df, anchor_target, max_days=7)

            if (
                py_last is not None
                and py_target is not None
                and py_last > 0
                and last_value > 0
            ):
                ratio = last_value / py_last
                ratio = max(0.5, min(2.0, ratio))
                prediction = py_target * ratio
            else:
                # Fallback: persistence
                prediction = last_value
        else:
            # Long-lag: current-season scaled prior-year
            anchor_target = target_end_date - timedelta(days=365)
            anchor_last = last_date - timedelta(days=365)

            py_target = find_nearest_value(df, anchor_target, max_days=7)
            py_last = find_nearest_value(df, anchor_last, max_days=7)

            if py_target is not None:
                if py_last is not None and py_last > 0:
                    prediction = py_target * (last_value / py_last)
                else:
                    # Fallback to raw prior-year
                    prediction = py_target
            else:
                # Fallback: median of last min(12, len(df)) values
                n = min(12, len(df))
                prediction = df["admissions"].iloc[-n:].median()

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
