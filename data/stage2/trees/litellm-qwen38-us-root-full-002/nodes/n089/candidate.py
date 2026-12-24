#!/usr/bin/env python3
"""
Peak-ratio scaled analogue for long lag, momentum-adjusted persistence for short lag.

Mechanism:
- Read history.csv and task.json; sort by date.
- Let n = len(df), last_date = df['date'].iloc[-1], last_val = df['admissions'].iloc[-1].
- If n == 0: prediction = 0.
- If n == 1: prediction = last_val.
- Else compute w = (target_end_date - last_date).days / 7.0.
- If w <= 4 (short lag branch):
  - If n >= 2: delta = last_val - prev_val; prediction = last_val + 0.3 * delta.
  - Fallback (n < 2): prediction = last_val (pure persistence).
- If w > 4 (long lag branch):
  1. Find the same-week analogue from the most recent year (as in parent) -> analogue_val.
  2. Define current flu season: all rows from the most recent October 1 (or first row if none)
     through the last observation. Compute current_peak = max admissions in this range.
  3. Define previous flu season: the 52 weeks immediately before the current season start.
     Compute prev_peak = max admissions in that range.
  4. If prev_peak > 0 and previous season data exists:
       ratio = current_peak / prev_peak; ratio = clip(ratio, 0.5, 2.0);
       prediction = analogue_val * ratio.
  5. Fallback: if prev_peak is 0 or no previous season data exists, use analogue_val
     (parent behavior).
  6. Clip to >= 0.

Deviation from parent:
The long-lag branch scales the same-week analogue by the ratio of the current flu season's
peak to the previous flu season's peak (clipped to [0.5, 2.0]). This accounts for
inter-annual severity differences: if the just-ended season was more severe than the one
before it, the analogue from the prior year is scaled up accordingly. The short-lag branch
is unchanged from the parent (momentum-adjusted persistence with alpha=0.3).
"""

import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def saturday_of_iso_week(year, week):
    """Return the Saturday (as datetime) of the given ISO week in the given calendar year."""
    jan4 = datetime(year, 1, 4)
    monday_w1 = jan4 - timedelta(days=jan4.weekday())
    monday_target = monday_w1 + timedelta(weeks=week - 1)
    saturday = monday_target + timedelta(days=5)
    return saturday


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(df["admissions"].iloc[0])
    else:
        last_obs_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])
        w = (target_end_date - last_obs_date).days / 7.0

        if w <= 4:
            # Momentum-adjusted persistence for short lag
            prev_val = float(df["admissions"].iloc[-2])
            delta = last_val - prev_val
            alpha = 0.3
            prediction = last_val + alpha * delta
        else:
            # Long lag branch: peak-ratio scaled analogue
            # Step 1: Find same-week analogue from the most recent year
            target_iso = target_end_date.isocalendar()
            target_week = target_iso[1]  # ISO week number

            years = sorted(df["date"].dt.year.unique(), reverse=True)

            analogue_val = None
            for year in years:
                candidate = saturday_of_iso_week(int(year), target_week)
                candidate_ts = pd.Timestamp(candidate)

                diffs = (df["date"] - candidate_ts).abs()
                min_diff = diffs.min()

                if min_diff <= pd.Timedelta(days=7):
                    idx = diffs.idxmin()
                    analogue_val = float(df["admissions"].iloc[idx])
                    break

            if analogue_val is None:
                # Fallback: median of admissions in the same calendar month as target_end_date
                target_month = target_end_date.month
                same_month = df[df["date"].dt.month == target_month]
                if len(same_month) > 0:
                    analogue_val = float(same_month["admissions"].median())
                else:
                    analogue_val = float(df["admissions"].median())

            # Step 2: Define current flu season
            # Most recent October 1 on or before last_obs_date
            if last_obs_date.month >= 10:
                season_start_year = last_obs_date.year
            else:
                season_start_year = last_obs_date.year - 1
            season_start = pd.Timestamp(year=season_start_year, month=10, day=1)

            # If season_start is before the first observation, use first observation date
            if season_start < df["date"].iloc[0]:
                season_start = df["date"].iloc[0]

            current_season = df[df["date"] >= season_start]
            if len(current_season) > 0:
                current_peak = float(current_season["admissions"].max())
            else:
                current_peak = 0.0

            # Step 3: Define previous flu season (52 weeks immediately before current season start)
            prev_season_end = season_start - pd.Timedelta(days=1)
            prev_season_start = season_start - pd.Timedelta(weeks=52)

            prev_season = df[
                (df["date"] >= prev_season_start) & (df["date"] <= prev_season_end)
            ]
            if len(prev_season) > 0:
                prev_peak = float(prev_season["admissions"].max())
            else:
                prev_peak = 0.0

            # Step 4: Compute ratio and scale analogue
            if prev_peak > 0:
                ratio = current_peak / prev_peak
                ratio = max(0.5, min(2.0, ratio))
                prediction = analogue_val * ratio
            else:
                # Step 5: Fallback to unscaled analogue (parent behavior)
                prediction = analogue_val

        prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
