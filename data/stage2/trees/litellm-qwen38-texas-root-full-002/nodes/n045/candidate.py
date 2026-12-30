#!/usr/bin/env python3
"""
Hybrid persistence + 52-week-aligned seasonal ratio for weekly Texas influenza
hospital admissions forecasting.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- If gap_days <= 30 (short-lag branch):
  Use weighted persistence: 0.5*last + 0.3*second_last + 0.2*third_last
  (adjusted for fewer available observations)
- If gap_days > 30 (long-lag branch):
  For both target_ref and recent_ref, try candidate offsets 364, 365, 366 days.
  For each offset, find the nearest observation within 14 days.
  Select the candidate with the smallest date distance; ties break to 364.
  If no candidate within 14 days, expand to 28 days. If still none, use median.
  ratio = latest_admission / recent_anchor, clipped [0.1, 5.0]
  (if recent_anchor <= 0, ratio = 1.0)
  prediction = max(0, target_anchor * ratio)

Rationale (direction n021-d001):
Since all observation dates are Saturdays, a 364-day (52-week) offset preserves
day-of-week alignment exactly. The parent used a single 365-day reference and
let nearest-week selection determine the seasonal phase, which could land on
an adjacent week and introduce seasonal-phase noise. By trying 364/365/366 and
selecting the closest match (preferring 364 on ties), we reduce this noise,
especially on the 7 long-lag origins where the seasonal ratio dominates.

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_admission(df, ref_date, max_days=14):
    """Find the admission value of the row closest to ref_date within max_days.
    Returns (value, distance) or (None, None) if no row falls within the window."""
    mask = (df["date"] >= ref_date - pd.Timedelta(days=max_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=max_days)
    )
    subset = df[mask]
    if subset.empty:
        return None, None
    distances = (subset["date"] - ref_date).abs()
    idx = distances.idxmin()
    return float(df.loc[idx, "admissions"]), int(distances.min().days)


def find_best_seasonal_anchor(df, ref_date_base):
    """Try offsets 364, 365, 366 from ref_date_base. For each, find nearest
    observation within 14 days. Select the one with smallest date distance,
    tie-breaking to offset 364. If none within 14 days, expand to 28.
    If still none, return overall median."""
    offsets = [364, 365, 366]

    # Try 14-day window first
    best_value = None
    best_distance = None
    best_offset = None

    for offset in offsets:
        ref_date = ref_date_base - pd.Timedelta(days=offset)
        value, dist = find_nearest_admission(df, ref_date, max_days=14)
        if value is not None:
            # Tie-break: prefer smaller offset (364 first)
            if (
                best_distance is None
                or dist < best_distance
                or (dist == best_distance and offset < best_offset)
            ):
                best_value = value
                best_distance = dist
                best_offset = offset

    if best_value is not None:
        return best_value

    # Expand to 28-day window
    best_value = None
    best_distance = None
    best_offset = None

    for offset in offsets:
        ref_date = ref_date_base - pd.Timedelta(days=offset)
        value, dist = find_nearest_admission(df, ref_date, max_days=28)
        if value is not None:
            if (
                best_distance is None
                or dist < best_distance
                or (dist == best_distance and offset < best_offset)
            ):
                best_value = value
                best_distance = dist
                best_offset = offset

    if best_value is not None:
        return best_value

    # Fallback: overall median
    return float(df["admissions"].median())


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: filter to rows <= target_end_date
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    elif len(df) == 1:
        # Fallback: single observation regardless of gap
        prediction = float(df["admissions"].iloc[0])
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 30:
            # Short-lag branch: weighted persistence
            n = len(df)
            if n >= 3:
                last = float(df["admissions"].iloc[-1])
                second_last = float(df["admissions"].iloc[-2])
                third_last = float(df["admissions"].iloc[-3])
                prediction = 0.5 * last + 0.3 * second_last + 0.2 * third_last
            else:
                # n == 2 (n == 1 handled above)
                last = float(df["admissions"].iloc[-1])
                second_last = float(df["admissions"].iloc[-2])
                prediction = 0.6 * last + 0.4 * second_last
        else:
            # Long-lag branch: 52-week-aligned seasonal ratio
            # Find target_anchor: best match among 364/365/366 before target_end_date
            target_anchor = find_best_seasonal_anchor(df, target_end_date)

            # Find recent_anchor: best match among 364/365/366 before last_date
            recent_anchor = find_best_seasonal_anchor(df, last_date)

            # Compute ratio
            if recent_anchor > 0:
                ratio = latest_admission / recent_anchor
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0

            prediction = max(0.0, target_anchor * ratio)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
