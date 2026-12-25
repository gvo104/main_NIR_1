"""
Seasonal blend of persistence and previous-year same-week.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days > 28 (long-lag): use previous-year same-week (target_end_date - 364 days),
     with nearest-row search within 7 days, fallback to y_last.
  7. If gap_days <= 28 (short-lag): candidate = target_end_date - 364 days.
     Search for a row within 7 days of candidate in filtered history.
     If found: forecast = 0.6 * y_last + 0.4 * prev_year_val.
     If not found: forecast = y_last (pure persistence).
  8. Clip to max(0, forecast). Replace non-finite with 0.0.
  9. Write prediction.json.

Applicability:
  The short-lag branch now incorporates seasonal context from the previous year's
  same week, blended with the current level. This is expected to reduce MAE when
  the current season tracks a similar trajectory to last year, as the previous-year
  value captures the typical magnitude at this point in the flu season.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28, candidate=2024-11-23-364d=2023-11-25, admissions=4387.
  forecast = 0.6*2516 + 0.4*4387 = 1509.6 + 1754.8 = 3264.4.
  Expected prediction: approximately 3264.4.
"""

import json
import os

import numpy as np
import pandas as pd


def find_prev_year_value(df, candidate):
    """Find the admissions value nearest to candidate date within 7 days.

    Prefers smaller |day_diff|, then earlier date on ties.
    Returns None if no row found within 7 days.
    """
    # Check if candidate is exactly in the history
    mask_exact = df["date"] == candidate
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Search for nearest row within 7 days of candidate
    day_diffs = (df["date"] - candidate).dt.days
    within_7 = day_diffs.abs() <= 7
    if within_7.any():
        candidates = df[within_7].copy()
        candidates["abs_diff"] = (candidates["date"] - candidate).dt.days.abs()
        # Sort by abs_diff ascending, then by date ascending (earlier preferred)
        candidates = candidates.sort_values(
            ["abs_diff", "date"], ascending=[True, True]
        )
        return float(candidates["admissions"].iloc[0])

    return None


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

        if gap_days > 28:
            # Long-gap branch: use previous year same-week
            candidate = target_end_date - pd.Timedelta(days=364)
            prev_year_val = find_prev_year_value(df, candidate)
            if prev_year_val is not None:
                forecast = prev_year_val
            else:
                # Fallback to y_last
                forecast = y_last
        else:
            # Short-lag branch: blend of persistence and previous-year same-week
            candidate = target_end_date - pd.Timedelta(days=364)
            prev_year_val = find_prev_year_value(df, candidate)
            if prev_year_val is not None:
                forecast = 0.6 * y_last + 0.4 * prev_year_val
            else:
                # Fallback to pure persistence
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
