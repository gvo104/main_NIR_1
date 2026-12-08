#!/usr/bin/env python3
"""
Damped seasonal-ratio short-lag forecast for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (target_lag_days <= 14): Damped seasonal-ratio projection.
  Compute target_anchor = target_end_date - 364d and recent_anchor = last_date - 364d.
  Find the closest history row to each anchor within 35 days (ties broken by earlier date).
  If either analogue is missing or recent_val <= 0, fall back to persistence (last_val).
  Otherwise compute ratio = clip(last_val / recent_val, 0.5, 2.0),
  scaled = target_val * ratio, and prediction = 0.5 * last_val + 0.5 * scaled.
  This projects the last value along the prior-year seasonal shape, damped 50% toward
  the raw last value to limit noise.

- Long-lag regime (target_lag_days > 14): Weighted multi-point annual analogue (parent behavior).
  Anchor = target_end_date - 364d. Find up to 3 closest rows within 21 days,
  inverse-distance weighted average. Fallback: median of all observations.

Fallbacks:
- 0 rows: predict 0.0
- 1 row: predict that value
- Short-lag: if either analogue missing or recent_val <= 0, predict last_val
- Long-lag: if no rows within 21 days, median of all observations
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_within(df, anchor, max_days=35):
    """Find the row in df closest to anchor date within max_days.
    Ties broken by earlier date. Returns the row (Series) or None."""
    date_diffs = (df["date"] - anchor).abs()
    mask = date_diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask].copy()
    candidates["abs_diff_days"] = date_diffs[mask].dt.days

    if len(candidates) == 0:
        return None

    min_diff = candidates["abs_diff_days"].min()
    tied = candidates[candidates["abs_diff_days"] == min_diff]

    # On ties, pick the earlier date
    tied = tied.sort_values("date")
    return tied.iloc[0]


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    if n_rows == 0:
        prediction = 0.0
    elif n_rows == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_observed_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        target_lag_days = (target_end_date - last_observed_date).days

        if target_lag_days <= 14:
            # Short-lag: damped seasonal-ratio projection
            target_anchor = target_end_date - pd.Timedelta(days=364)
            recent_anchor = last_observed_date - pd.Timedelta(days=364)

            target_row = find_closest_within(df, target_anchor, max_days=35)
            recent_row = find_closest_within(df, recent_anchor, max_days=35)

            if (
                target_row is None
                or recent_row is None
                or float(recent_row["admissions"]) <= 0
            ):
                prediction = last_val
            else:
                target_val = float(target_row["admissions"])
                recent_val = float(recent_row["admissions"])
                ratio = float(np.clip(last_val / recent_val, 0.5, 2.0))
                scaled = target_val * ratio
                prediction = 0.5 * last_val + 0.5 * scaled
        else:
            # Long-lag: weighted multi-point annual analogue (parent behavior)
            anchor = target_end_date - pd.Timedelta(days=364)

            date_diffs = (df["date"] - anchor).abs()
            mask = date_diffs <= pd.Timedelta(days=21)
            candidates = df[mask].copy()
            candidates["abs_diff_days"] = date_diffs[mask].dt.days

            if len(candidates) == 0:
                prediction = float(df["admissions"].median())
            else:
                if len(candidates) > 3:
                    candidates = candidates.nsmallest(3, "abs_diff_days")

                weights = 1.0 / (1.0 + candidates["abs_diff_days"].values.astype(float))
                weights = weights / weights.sum()

                prediction = float(
                    np.dot(weights, candidates["admissions"].values.astype(float))
                )

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
