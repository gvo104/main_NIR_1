#!/usr/bin/env python3
"""
Seasonal Proximity Gating for weekly Texas influenza hospital admissions.

Mechanism:
1. Compute d0 = target_end_date - 364 days (52-week analogue date).
2. Compute the circular day-of-year distance between the last observation date
   and target_end_date.
3. If distance <= 90 days (same season): apply ratio scaling
   (recent * analogue / pre_analogue, with fallbacks).
4. If distance > 90 days (cross-season): use the direct 52-week analogue value.
   If no analogue found, use mean of last 3 observations.
5. Fallback for zero denominators in same-season branch: fall back to direct
   analogue, then mean of last 3.
6. Clamp to nonnegative finite.

Applicability: The ratio scaling is physically meaningful only when the recent
observation is in the same season as the target. For long-lag origins where the
last observation is from a different season (e.g., spring value predicting fall),
the ratio product is nonsensical. The gate prevents this by falling back to the
direct analogue for cross-season cases.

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


def circular_day_of_year_distance(date1, date2):
    """Compute circular day-of-year distance between two dates (0-182)."""
    doy1 = date1.timetuple().tm_yday
    doy2 = date2.timetuple().tm_yday
    diff = abs(doy1 - doy2)
    return min(diff, 365 - diff)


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
        d1 = pd.Timestamp(target_end_date - timedelta(days=378))

        # Find analogue and pre_analogue
        analogue = find_value_at_date(df, d0, max_diff_days=14)
        pre_analogue = find_value_at_date(df, d1, max_diff_days=14)

        # Get the most recent observation
        recent = float(df.iloc[-1]["admissions"])
        last_obs_date = df.iloc[-1]["date"].to_pydatetime()

        # Compute circular day-of-year distance between last obs and target
        seasonal_distance = circular_day_of_year_distance(
            last_obs_date, target_end_date
        )

        if seasonal_distance <= 90:
            # Same season: apply ratio scaling
            if pre_analogue is not None and pre_analogue > 0 and analogue is not None:
                ratio = analogue / pre_analogue
                prediction = recent * ratio
            else:
                # Fallback: direct analogue
                if analogue is not None:
                    prediction = analogue
                else:
                    # Mean of last 3 observations
                    last_n = min(3, len(df))
                    prediction = float(df["admissions"].tail(last_n).mean())
        else:
            # Cross-season: use direct 52-week analogue
            if analogue is not None:
                prediction = analogue
            else:
                # Mean of last 3 observations
                last_n = min(3, len(df))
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
