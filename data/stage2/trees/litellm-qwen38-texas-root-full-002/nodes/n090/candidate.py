#!/usr/bin/env python3
"""
Short-lag blend of seasonal ratio and latest persistence for weekly Texas
influenza hospital admissions.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- Compute seasonal_ratio_forecast:
    target_ref = target_end_date - 365 days
    target_anchor = nearest observation to target_ref within ±14 days,
      expanding to ±28 days, else overall median.
    recent_ref = last_date - 365 days
    recent_anchor = nearest observation to recent_ref within ±14 days,
      expanding to ±28 days, else overall median.
    ratio = latest_admission / recent_anchor, clipped to [0.1, 5.0]
      (if recent_anchor <= 0, ratio = 1.0)
    seasonal = max(0, target_anchor * ratio)
- If gap_days <= 30: prediction = 0.7 * seasonal + 0.3 * latest_admission
- If gap_days > 30: prediction = seasonal

Rationale:
For short-lag origins (gap <= 30 days), the latest observation is only
~2 weeks before the target and carries current-season state. The parent
seasonal-ratio discards this as a direct anchor. Blending 70% seasonal
ratio with 30% latest persistence should reduce error from noisy
prior-year target anchors while preserving seasonal timing.

Deviations from parent:
The parent used pure seasonal-ratio for all origins. This version adds
a 30% latest-persistence component when gap_days <= 30, per direction
n044-d000.

Fallbacks:
- Empty history -> 0
- One row -> that row's value
- Missing anchors after expansion -> overall median
- Non-finite final prediction -> 0
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admission(df, ref_date, max_days=14):
    """Find the admission value of the row closest to ref_date within max_days.
    Returns None if no row falls within the window."""
    mask = (df["date"] >= ref_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=max_days)
    )
    subset = df[mask]
    if subset.empty:
        return None
    distances = (subset["date"] - ref_date).abs()
    idx = distances.idxmin()
    return float(df.loc[idx, "admissions"])


def seasonal_ratio_forecast(df, target_end_date, last_date, latest_admission):
    """Compute seasonal-ratio forecast using prior-year anchors."""
    # Find target_anchor: nearest to target_end_date - 365
    target_ref = target_end_date - pd.Timedelta(days=365)
    target_anchor = find_nearest_admission(df, target_ref, max_days=14)
    if target_anchor is None:
        target_anchor = find_nearest_admission(df, target_ref, max_days=28)
    if target_anchor is None:
        target_anchor = float(df["admissions"].median())

    # Find recent_anchor: nearest to last_date - 365
    recent_ref = last_date - pd.Timedelta(days=365)
    recent_anchor = find_nearest_admission(df, recent_ref, max_days=14)
    if recent_anchor is None:
        recent_anchor = find_nearest_admission(df, recent_ref, max_days=28)
    if recent_anchor is None:
        recent_anchor = float(df["admissions"].median())

    # Compute ratio
    if recent_anchor > 0:
        ratio = latest_admission / recent_anchor
        ratio = float(np.clip(ratio, 0.1, 5.0))
    else:
        ratio = 1.0

    return max(0.0, target_anchor * ratio)


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= issue_date and <= target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] <= target_end_date)].reset_index(
        drop=True
    )

    if df.empty:
        prediction = 0.0
    elif len(df) == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        seasonal = seasonal_ratio_forecast(
            df, target_end_date, last_date, latest_admission
        )

        if gap_days <= 30:
            prediction = 0.7 * seasonal + 0.3 * latest_admission
        else:
            prediction = seasonal

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
