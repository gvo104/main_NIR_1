#!/usr/bin/env python3
"""
Growth-corrected YoY ratio for weekly NY flu admissions forecasting.

Mechanism:
- Compute weeks_ahead = (target_end_date - last_date).days / 7.0
- S_target = admissions of row closest to (target_end_date - 364 days)
- If weeks_ahead > 4: prediction = S_target (pure seasonal naive)
- Else (short-lag):
  - base = S_target * (last / denom) where denom = admissions closest to (last_date - 364d)
  - Fallback to S_target if denom = 0
  - Compute growth = last / second_last if second_last > 0
    else growth = last / mean(prior up to 3) if that mean > 0
    else growth = 1
  - If growth > 2: correction = min(growth**0.2, 1.3); prediction = base * correction
  - Else: prediction = base
- Clamp to max(0, prediction)

Rationale: During rapid season onset (WoW growth > 2x), the YoY intensity ratio
is still increasing, so the current ratio underestimates the ratio at the target
week. A conservative multiplicative correction (growth^0.2, capped at 1.3)
captures this upward drift without overcorrecting.

Deviation from parent: The parent used a 2-week smoothed numerator/denominator.
This direction uses a single-week last/denom for the base ratio, then applies a
growth correction when the season is accelerating rapidly. This is more responsive
to sudden jumps in admissions at season onset.
"""

import json
import os

import numpy as np
import pandas as pd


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
        last_date = df["date"].iloc[-1]
        weeks_ahead = (target_end_date - last_date).days / 7.0

        # S_target: admissions of row closest to target_end_date - 364 days
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs_target = (df["date"] - target_last_year).abs()
        idx_target = diffs_target.idxmin()
        S_target = float(df["admissions"].iloc[idx_target])

        if weeks_ahead > 4:
            # Long-lag: pure seasonal naive
            prediction = S_target
        else:
            # Short-lag: YoY ratio with growth correction
            last = float(df["admissions"].iloc[-1])

            # denom = admissions closest to (last_date - 364d)
            last_date_ly = last_date - pd.Timedelta(days=364)
            diffs_denom = (df["date"] - last_date_ly).abs()
            idx_denom = diffs_denom.idxmin()
            denom = float(df["admissions"].iloc[idx_denom])

            if denom > 0:
                base = S_target * (last / denom)
            else:
                # Fallback: pure seasonal naive
                base = S_target

            # Compute growth
            if n >= 2:
                second_last = float(df["admissions"].iloc[-2])
                if second_last > 0:
                    growth = last / second_last
                else:
                    # Fallback: last / mean(prior up to 3)
                    prior_count = min(n - 1, 3)
                    prior_mean = float(
                        df["admissions"].iloc[-(prior_count + 1) : -1].mean()
                    )
                    if prior_mean > 0:
                        growth = last / prior_mean
                    else:
                        growth = 1.0
            else:
                growth = 1.0

            if growth > 2:
                correction = min(growth**0.2, 1.3)
                prediction = base * correction
            else:
                prediction = base

    # Clamp to nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
