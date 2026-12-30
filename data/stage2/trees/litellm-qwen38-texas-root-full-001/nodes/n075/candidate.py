#!/usr/bin/env python3
"""
Interpolated 52-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. We use the observation at
the exact 52-week analogue date (target_end_date - 364 days). When that exact
date is not present in the history, we linearly interpolate between the released
weeks immediately before and after d0 (both within 7 days), producing a
date-specific estimate rather than repeating the same value for adjacent target
dates.

Steps:
1. Compute d0 = target_end_date - 364 days (exactly 52 weeks prior).
2. If a row has date == d0, prediction = that admissions value.
3. Else find the closest row before d0 (prev) and closest row after d0 (next),
   both within 7 days of d0.
   - If both exist and (next_date - prev_date).days > 0:
     prediction = prev_val + (next_val - prev_val) * (d0 - prev_date).days / (next_date - prev_date).days
   - If denominator is zero (shouldn't happen since prev < d0 < next), use mean.
   - If only one side exists, use that row's admissions.
4. If no row within 7 days of d0, fallback to mean of last min(4, len(df)) admissions.
5. If history is empty, prediction = 0.
6. Clamp to finite nonnegative.

Applicability: Best when the history contains observations bracketing the 52-week
analogue date. Interpolation preserves the seasonal mechanism while making
missing-date estimates date-specific, avoiding the repeated-prediction artifact
of the parent's nearest-within-7-days fallback.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Step 1: Look for exact match
        exact_mask = df["date"] == d0
        if exact_mask.any():
            prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Step 2: Find closest row before d0 (within 7 days) and closest row after d0 (within 7 days)
            prev_mask = (df["date"] < d0) & ((d0 - df["date"]).dt.days <= 7)
            next_mask = (df["date"] > d0) & ((df["date"] - d0).dt.days <= 7)

            prev_exists = prev_mask.any()
            next_exists = next_mask.any()

            if prev_exists and next_exists:
                # Get the closest prev (max date < d0 within 7 days)
                prev_candidates = df[prev_mask]
                prev_idx = prev_candidates["date"].idxmax()
                prev_date = prev_candidates.loc[prev_idx, "date"]
                prev_val = float(prev_candidates.loc[prev_idx, "admissions"])

                # Get the closest next (min date > d0 within 7 days)
                next_candidates = df[next_mask]
                next_idx = next_candidates["date"].idxmin()
                next_date = next_candidates.loc[next_idx, "date"]
                next_val = float(next_candidates.loc[next_idx, "admissions"])

                denom_days = (next_date - prev_date).days
                if denom_days > 0:
                    num_days = (d0 - prev_date).days
                    prediction = (
                        prev_val + (next_val - prev_val) * num_days / denom_days
                    )
                else:
                    # Denominator is zero (shouldn't happen since prev < d0 < next)
                    prediction = (prev_val + next_val) / 2.0
            elif prev_exists:
                prev_candidates = df[prev_mask]
                prev_idx = prev_candidates["date"].idxmax()
                prediction = float(prev_candidates.loc[prev_idx, "admissions"])
            elif next_exists:
                next_candidates = df[next_mask]
                next_idx = next_candidates["date"].idxmin()
                prediction = float(next_candidates.loc[next_idx, "admissions"])
            else:
                # Step 3: Fallback to mean of last 4 observations (or fewer)
                last_n = min(4, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
