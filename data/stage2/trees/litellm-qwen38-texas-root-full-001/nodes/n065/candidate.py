#!/usr/bin/env python3
"""
Long-lag direct analogue guard for weekly Texas influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv.
2. Filter rows to date <= issue_date and sort.
3. If empty, write 0.
4. recent = last admission; last_obs_date = last date.
5. lag_days = (target_end_date - last_obs_date).days.
6. If lag_days <= 21 (parent ratio mechanism):
   a. A = target_end_date - 364 days; analogue = value at A ±14.
   b. aligned_ref = value at (last_obs_date - 364) ±14.
   c. If analogue and aligned_ref > 0: prediction = recent * analogue / aligned_ref.
   d. Else if pre_ref = value at (target_end_date - 378) ±14 and pre_ref > 0 and analogue exists:
      prediction = recent * analogue / pre_ref.
   e. Else if analogue exists: prediction = analogue.
   f. Else: mean of last 3.
7. If lag_days > 21 (long-lag guard):
   a. A = target_end_date - 364 days; if analogue exists: prediction = analogue.
   b. Else: mean of last 3.
8. Clamp to finite nonnegative.

Rationale: When the last released observation is more than 21 days before
target_end_date, the current observation is from a different seasonal phase,
so the direct 52-week analogue should be used instead of multiplying it by
a long seasonal ratio. This reduces over-extrapolation on the 161-203 day
validation origins while leaving the 14-day origins on the parent ratio.

Applicability: The validation lag distribution has only 14-day and 161-203-day
origins, so a 21-day calendar-lag guard cleanly separates them.

Control trace (sample n065):
  target_end_date = 2024-11-16, last_obs_date = 2024-04-27
  lag_days = 203 > 21 → long-lag guard triggered
  A = 2024-11-16 - 364 = 2023-11-18 → analogue = 373
  prediction = 373 (not 150*373/110 = 508.64)

Material deviation: None. Implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, max_diff_days=14):
    """Find the admissions value at target_date (exact or nearest within max_diff_days)."""
    exact = df[df["date"] == target_date]
    if len(exact) > 0:
        return float(exact.iloc[0]["admissions"])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask = date_diff <= max_diff_days
    if mask.any():
        min_diff = date_diff[mask].min()
        closest = df.loc[date_diff[mask] == min_diff]
        return float(closest.iloc[0]["admissions"])

    return None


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
        # Get last observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Compute lag_days
        lag_days = (target_end_date - last_obs_date).days

        if lag_days <= 21:
            # Parent ratio mechanism
            # Step: Compute d0 = target_end_date - 364 days (52-week analogue)
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))
            analogue = find_value_at_date(df, d0, max_diff_days=14)

            # Compute aligned_ref_date = last_obs_date - 364 days
            aligned_ref_date = pd.Timestamp(last_obs_date - timedelta(days=364))
            aligned_ref = find_value_at_date(df, aligned_ref_date, max_diff_days=14)

            # Main mechanism - aligned seasonal ratio
            if aligned_ref is not None and aligned_ref > 0 and analogue is not None:
                prediction = recent * (analogue / aligned_ref)
            else:
                # Fallback - use pre_analogue (target_end_date - 378 days)
                d1 = pd.Timestamp(target_end_date - timedelta(days=378))
                pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

                if (
                    pre_analogue is not None
                    and pre_analogue > 0
                    and analogue is not None
                ):
                    prediction = recent * (analogue / pre_analogue)
                elif analogue is not None:
                    # Use analogue directly
                    prediction = analogue
                else:
                    # Mean of last 3 observations
                    last_n = min(3, len(df))
                    prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Long-lag guard: use direct 52-week analogue
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))
            analogue = find_value_at_date(df, d0, max_diff_days=14)

            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
                prediction = float(df["admissions"].tail(last_n).mean())

    # Clamp to nonnegative finite
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
