#!/usr/bin/env python3
"""
Long-lag base-weight decay at extreme gaps for weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- If gap_days <= 21: ratio-adaptive blend weight (unchanged from parent).
- If gap_days <= 60: medium branch (unchanged from parent).
- If gap_days <= 120: long branch (unchanged from parent).
- If gap_days > 120: off-season reset with adaptive base weight.
  (1) Find target_value: admissions closest to target_end_date - 364d within 21 days.
  (2) Find base_value: admissions closest to last_date - 364d within 21 days.
  (3) Set base_weight = 0.05 if gap_days >= 185, else base_weight = 0.15.
  (4) If target_value found and base_value found:
         forecast = (1 - base_weight) * target_value + base_weight * base_value
      If target_value found but base_value not found:
         forecast = (1 - base_weight) * target_value + base_weight * last_obs
      If target_value not found:
         Fallback to closest overall row to target_end_date - 364d, or mean of last min(3,n).

Rationale: As the availability gap grows beyond 185 days, the base week (last_date - 364d)
becomes farther from the prior-year target week and less seasonally informative. Reducing
the base weight from 0.15 to 0.05 lets the prior-year target anchor dominate while
preserving a small fallback component, improving forecasts on the largest-lag origins.

Control check: gap=203 >= 185, target_value=123 (2023-11-18), base_value=37 (2023-04-29),
  prediction = 0.95*123 + 0.05*37 = 118.7
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_within(df, target_date, max_days=21):
    """Find the row closest to target_date within max_days. Ties broken by earlier date.
    Returns the admissions value or None if no row is within range."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    if not mask.any():
        return None
    min_diff = diffs[mask].min()
    candidates = df[mask & (diffs == min_diff)]
    return candidates.sort_values("date").iloc[0]["admissions"]


def find_closest_overall(df, target_date):
    """Find the row closest to target_date without distance constraint. Ties broken by earlier date."""
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    candidates = df[diffs == min_diff]
    return candidates.sort_values("date").iloc[0]["admissions"]


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_obs = float(df["admissions"].iloc[-1])
    gap_days = (target_end_date - last_date).days

    target_value = None  # For NaN safety fallback

    if gap_days <= 21:
        # Ratio-adaptive blend weight
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue = None

        if seasonal_analogue is None or seasonal_analogue == 0:
            forecast = last_obs
        else:
            ratio = last_obs / seasonal_analogue
            if ratio < 0.5:
                weight_recent = 0.4
            elif ratio > 2.0:
                weight_recent = 0.6
            else:
                weight_recent = 0.5
            forecast = (
                weight_recent * last_obs + (1.0 - weight_recent) * seasonal_analogue
            )

    elif gap_days <= 60:
        # Medium branch
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean

    elif gap_days <= 120:
        # Long branch
        analogue_date = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - analogue_date).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=21):
            seasonal_analogue_target = float(df["admissions"].iloc[idx])
        else:
            seasonal_analogue_target = None

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
        else:
            forecast = float(df["admissions"].iloc[idx])

    else:
        # gap_days > 120: off-season reset with adaptive base weight
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        base_analogue_date = last_date - pd.Timedelta(days=364)

        target_value = find_closest_within(df, target_analogue_date, max_days=21)
        base_value = find_closest_within(df, base_analogue_date, max_days=21)

        # Adaptive base weight: reduce to 0.05 when gap >= 185 days
        base_weight = 0.05 if gap_days >= 185 else 0.15

        if target_value is not None:
            if base_value is not None:
                forecast = (1.0 - base_weight) * float(
                    target_value
                ) + base_weight * float(base_value)
            else:
                forecast = (1.0 - base_weight) * float(
                    target_value
                ) + base_weight * last_obs
        else:
            # Fallback: closest overall row to target_end_date - 364d
            fallback_value = find_closest_overall(df, target_analogue_date)
            if fallback_value is not None:
                forecast = float(fallback_value)
            else:
                n = min(3, len(df))
                forecast = float(df["admissions"].iloc[-n:].mean())

    # Ensure finite: if NaN, use target_value if available, else last_obs if finite, else 0
    if not np.isfinite(forecast):
        if target_value is not None and np.isfinite(float(target_value)):
            forecast = float(target_value)
        elif np.isfinite(last_obs):
            forecast = last_obs
        else:
            forecast = 0.0

    # Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
