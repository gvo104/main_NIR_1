#!/usr/bin/env python3
"""
Short-lag last-week forecast adjusted by one-year-ago target/current ratio.

Mechanism:
- Short-lag (gap <= 28 days): Blend the last observation with a seasonally-adjusted
  estimate. The seasonal adjustment uses the ratio of admissions one year ago at
  the target week vs one year ago at the current week, capped to [0.5, 2.5].
  forecast = 0.75 * last_val + 0.25 * (last_val * ratio)
  This captures within-season progression (rise or decline) that the raw last
  observation alone would miss.
- Long-lag (gap > 28 days): Mean of rows within ±14 days of target_end_date - 364 days;
  fallback to median of last 4 rows, then last_val.
- Clip to >= 0, ensure finite.

Deviation from parent: The parent used only last_val for short-lag. This version
blends with a seasonal ratio to capture within-season progression, which should
reduce MAE when the target week is historically higher or lower than the current
week (e.g., during seasonal rise or decline).
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(df, target_date, max_days=21):
    """Find the row in df closest to target_date within max_days.
    Ties choose the earlier date. Returns (date, admissions) or (None, None)."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    candidates = df[mask].copy()
    if len(candidates) == 0:
        return None, None
    candidates["_diff"] = (candidates["date"] - target_date).abs()
    # Sort by absolute difference, then by date (earlier first for ties)
    candidates = candidates.sort_values(["_diff", "date"])
    best = candidates.iloc[0]
    return best["date"], float(best["admissions"])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Coerce admissions to float, drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df[np.isfinite(df["admissions"])].reset_index(drop=True)

    # Filter: keep rows with date <= issue_date when issue_date is present
    if "issue_date" in task:
        issue_date = pd.Timestamp(task["issue_date"])
        df = df[df["date"] <= issue_date].reset_index(drop=True)

    # If no valid rows remain, write 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Get last observation
    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: blend last_val with seasonal ratio adjustment
        target_analogue = target_end_date - pd.Timedelta(days=364)
        cur_analogue = last_date - pd.Timedelta(days=364)

        target_ref_date, target_ref = find_closest_row(df, target_analogue, max_days=21)
        cur_ref_date, cur_ref = find_closest_row(df, cur_analogue, max_days=21)

        # If target_ref is missing or nonpositive, set forecast = last_val
        if target_ref is None or target_ref <= 0:
            forecast = last_val
        else:
            # If cur_ref is missing or <= 0, set ratio = 1
            if cur_ref is None or cur_ref <= 0:
                ratio = 1.0
            else:
                ratio = float(np.clip(target_ref / cur_ref, 0.5, 2.5))

            # seasonal = last_val * ratio if last_val > 0 else (target_ref if finite and positive else 0)
            if last_val > 0:
                seasonal = last_val * ratio
            else:
                seasonal = (
                    target_ref if (np.isfinite(target_ref) and target_ref > 0) else 0.0
                )

            forecast = 0.75 * last_val + 0.25 * seasonal
    else:
        # Long-lag: annual analogue with multi-week average
        analogue_date = target_end_date - pd.Timedelta(days=364)
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_val

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_val)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
