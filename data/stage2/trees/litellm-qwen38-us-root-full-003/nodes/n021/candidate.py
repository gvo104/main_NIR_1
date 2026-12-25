"""
Long-gap previous-year same-week analogue.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days <= 28: forecast = y_last (short-lag: use most recent level).
  7. Else (long-lag): candidate = target_end_date - 364 days (preserves Saturday).
     - If candidate exists exactly in filtered history, use its admissions.
     - Otherwise, find nearest row within 7 days of candidate,
       preferring smaller |day_diff|, then earlier date on ties.
     - If no row found within 7 days, fallback to y_last.
  8. Clip to max(0, forecast), replace nonfinite with 0.0.
  9. Write prediction.json.

Applicability:
  When the latest released observation is more than 28 days before
  target_end_date, the current level is from a different season. The same
  Saturday 364 days earlier carries the target's seasonal state and is
  expected to reduce MAE on the 7 long-lag origins.

Control check:
  issue_date=2024-11-06, target_end_date=2024-11-16, last obs=2024-04-27 (2337).
  gap_days=203 > 28, candidate=2024-11-16-364d=2023-11-18, admissions=3422.
  Expected prediction: 3422.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter: date <= issue_date and date < target_end_date
    df = df[(df["date"] <= issue_date) & (df["date"] < target_end_date)].reset_index(
        drop=True
    )

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = df["date"].iloc[-1]
        y_last = float(df["admissions"].iloc[-1])
        gap_days = (target_end_date - last_date).days

        if gap_days <= 28:
            forecast = y_last
        else:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)

            # Check if candidate is exactly in the history
            mask_exact = df["date"] == candidate
            if mask_exact.any():
                forecast = float(df.loc[mask_exact, "admissions"].iloc[0])
            else:
                # Search for nearest row within 7 days of candidate
                day_diffs = (df["date"] - candidate).dt.days
                within_7 = day_diffs.abs() <= 7
                if within_7.any():
                    candidates = df[within_7].copy()
                    candidates["abs_diff"] = (
                        candidates["date"] - candidate
                    ).dt.days.abs()
                    # Sort by abs_diff ascending, then by date ascending (earlier preferred)
                    candidates = candidates.sort_values(
                        ["abs_diff", "date"], ascending=[True, True]
                    )
                    forecast = float(candidates["admissions"].iloc[0])
                else:
                    # Fallback to y_last
                    forecast = y_last

    # Ensure finite and nonnegative
    forecast = max(0.0, float(forecast))
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
