#!/usr/bin/env python3
"""
Center-weighted local seasonal anchor for weekly NY influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Compute target_last_year = target_end_date - 364 days.
3. Find all history rows within 28 days of target_last_year.
4. If no rows within 28 days: anchor_val = None (fall back to latest_val).
5. If exactly 1 row: anchor_val = that row's admissions (parent behavior).
6. If 2+ rows: select up to 5 closest to target_last_year, assign proximity-based
   weights (closest=3, next=2, farthest=1), compute weighted average as anchor_val.
7. Compute lag_days = (target_end_date - latest_date).days.
8. If lag_days > 28 (stale): prediction = anchor_val (or latest_val if None).
9. If lag_days <= 28 (fresh): compute ratio = latest_val / its prior-year counterpart
   (clipped [0.25, 4.0]). If denom <= 0 or missing: prediction = anchor_val (or latest_val).
   Otherwise: prediction = anchor_val * ratio.
10. Clamp to finite nonnegative.

Deviation from parent: Replaces the single-week YoY anchor with a center-weighted
average of up to 5 nearby weeks, reducing sensitivity to atypical single-week values
and better capturing the local seasonal shape around the target week's prior-year
counterpart.
"""

import json
import os
import math

import pandas as pd


def compute_weighted_anchor(df, target_last_year, window_days=28):
    """Compute weighted average of up to 5 rows closest to target_last_year within window.

    Returns None if no rows exist within the window.
    Returns the single value if only one row exists (parent behavior).
    """
    mask = (df["date"] - target_last_year).abs() <= pd.Timedelta(days=window_days)
    candidates = df[mask].copy()

    if len(candidates) == 0:
        return None

    if len(candidates) == 1:
        return float(candidates["admissions"].iloc[0])

    # Sort by absolute distance to target_last_year (closest first)
    candidates["dist"] = (candidates["date"] - target_last_year).abs()
    candidates = candidates.sort_values("dist").reset_index(drop=True)

    # Take up to 5 closest
    candidates = candidates.head(5)
    n_sel = len(candidates)

    # Assign weights: closest gets highest weight
    if n_sel == 5:
        weights = [3, 2, 2, 1, 1]
    elif n_sel == 4:
        weights = [3, 2, 2, 1]
    elif n_sel == 3:
        weights = [3, 2, 1]
    else:  # n_sel == 2
        weights = [2, 1]

    total_weight = sum(weights)
    anchor_val = (
        sum(w * v for w, v in zip(weights, candidates["admissions"].values))
        / total_weight
    )
    return float(anchor_val)


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        # Treat non-finite admissions as 0
        df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce").fillna(0)

        latest_date = df["date"].iloc[-1]
        latest_val = float(df["admissions"].iloc[-1])

        # lag_days: how far the latest observation is from target
        lag_days = (target_end_date - latest_date).days
        if lag_days < 0:
            lag_days = 0

        # Compute center-weighted anchor
        target_last_year = target_end_date - pd.Timedelta(days=364)
        anchor_val = compute_weighted_anchor(df, target_last_year, window_days=28)

        if lag_days > 28:
            # Stale: use unadjusted anchor
            if anchor_val is not None:
                prediction = anchor_val
            else:
                prediction = latest_val
        else:
            # Fresh: try ratio adjustment
            latest_last_year = latest_date - pd.Timedelta(days=364)
            diffs2 = (df["date"] - latest_last_year).abs()
            idx_denom = diffs2.idxmin()
            min_diff2_days = diffs2.iloc[idx_denom].days

            if min_diff2_days <= 28:
                denom = float(df["admissions"].iloc[idx_denom])
            else:
                denom = 0.0

            if denom > 0:
                ratio = latest_val / denom
                ratio = max(0.25, min(4.0, ratio))
                base = anchor_val if anchor_val is not None else latest_val
                prediction = base * ratio
            else:
                # No valid denominator: fall back to anchor or latest
                prediction = anchor_val if anchor_val is not None else latest_val

    # Clamp to finite nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
