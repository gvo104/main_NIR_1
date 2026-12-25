

```python
"""
Short-lag prior-year growth-ratio analog for weekly US influenza hospital admissions.

Mechanism:
  1. Read task.json and history.csv. Parse dates, sort by date.
  2. Filter: keep rows with date <= issue_date and date < target_end_date.
  3. If no rows remain, forecast = 0.0.
  4. Let last_date, y_last = latest row in filtered history.
  5. Compute gap_days = (target_end_date - last_date).days.
  6. If gap_days > 28 (long-lag): use previous-year same-week (target_end_date - 364 days),
     with nearest-row search within 7 days, fallback to y_last.
  7. If gap_days <= 28 (short-lag):
     a. Find prev_last: nearest row to (last_date - 364d) within 7 days.
     b. Find prev_target: nearest row to (target_end_date - 364d) within 7 days.
     c. If prev_last exists and prev_last > 0 and prev_target exists:
        ratio = prev_target / prev_last, clipped to [0.25, 4.0]
        forecast = y_last * ratio
     d. If prev_last is missing or zero (or prev_target missing):
        fallback = 0.6 * y_last + 0.4 * prev_target (if prev_target exists), else y_last
  8. Clip to max(0, forecast). Replace non-finite with 0.0.
  9. Write prediction.json.

Applicability:
  The growth-ratio approach scales the current season's latest level by the prior year's
  one-week growth shape (prev_target / prev_last). This captures the seasonal acceleration
  or deceleration that a simple blend of current level and prior-year target misses,
  particularly in rising early-season weeks where the current season is already established.

Control check:
  issue_date=2024-11-13, target_end_date=2024-11-23, last obs=2024-11-09 (2516).
  gap_days=14 <= 28.
  prev_last candidate: 2024-11-09 - 364d = 2023-11-11, found 2776.
  prev_target candidate: 2024-11-23 - 364d = 2023-11-25, found 4387.
  ratio = 4387/2776 ≈ 1.5803, within [0.25, 4.0].
  forecast = 2516 * (4387/2776) ≈ 3976.1.
  This exceeds the parent's 3264.4 (which used 0.6*2516 + 0.4*4387).
"""

import json
import os

import numpy as np
import pandas as pd


def find_nearest_value(df, candidate_date, max_days=7):
    """Find the admissions value nearest to candidate_date within max_days.

    Prefers exact match, then min |day_diff|, then earlier date on ties.
    Returns None if no row found within max_days.
    """
    if len(df) == 0:
        return None

    # Check exact match first
    mask_exact = df["date"] == candidate_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    # Search for nearest row within max_days of candidate
    day_diffs = (df["date"] - candidate_date).dt.days
    within = day_diffs.abs() <= max_days
    if within.any():
        candidates = df[within].copy()
        candidates["abs_diff"] = (candidates["date"] - candidate_date).dt.days.abs()
        # Sort by abs_diff ascending, then by date ascending (earlier preferred on ties)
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
            prev_year_val = find_nearest_value(df, candidate)
            if prev_year_val is not None:
                forecast = prev_year_val
            else:
                # Fallback to y_last
                forecast = y_last
        else:
            # Short-lag branch: growth-ratio analog
            # Find prev_last: nearest to last_date - 364d
            prev_last_candidate = last_date - pd.Timedelta(days=364)
            prev_last = find_nearest_value(df, prev_last_candidate)

            # Find prev_target: nearest to target_end_date - 364d
            prev_target_candidate = target_end_date - pd.Timedelta(days=364)
            prev_target = find_nearest_value(df, prev_target_candidate)

            if prev_last is not None and prev_last > 0 and prev_target is not None:
                ratio = prev_target / prev_last
                ratio = max(0.25, min(4.0, ratio))
                forecast = y_last * ratio
            else:
                # Fallback: parent short-lag blend
                if prev_target is not None:
                    forecast = 0.6 * y_last + 0.4 * prev_target
                else:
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
```