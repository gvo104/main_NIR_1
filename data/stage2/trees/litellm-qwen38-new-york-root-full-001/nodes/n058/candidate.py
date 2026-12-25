"""
Short-lag seasonal growth scaling (direction n028-d000).

Mechanism:
  - Read task.json for target_end_date and issue_date; read history.csv.
  - Filter history to date <= issue_date, sort by date.
  - If empty or last admissions nonfinite, write 0.
  - Let last_date, last_val be the final row. gap = (target_end_date - last_date).days.

  Short-lag branch (gap <= 28 days):
    - ly_target = target_end_date - 364 days
    - ly_last = last_date - 364 days
    - Find the closest available row to ly_target (tie-break: earlier date).
    - Find the closest available row to ly_last (tie-break: earlier date).
    - If either closest row is more than 28 days from its anchor, or nonfinite,
      fall back to pred = last_val.
    - If last_val == 0, pred = 0.
    - If ly_last value > 0: ratio = ly_target_val / ly_last_val;
      if 0.25 <= ratio <= 4.0, pred = last_val * ratio; else pred = last_val.
    - If ly_last value <= 0, pred = last_val.

  Long-lag branch (gap > 28 days, unchanged from parent):
    - seasonal_val = closest row to (target_end_date - 364 days).
    - If both seasonal_val and last_val positive: sqrt(seasonal_val * last_val).
    - If exactly one positive: the positive value.
    - If both zero: 0.
    - If seasonal_val missing or nonfinite: last_val.

  Clamp to max(0.0, prediction) and write to ./working/prediction.json.

Control check (sample n028):
  - target_end_date = 2024-11-23, last_date = 2024-11-09, gap = 14 <= 28.
  - ly_target = 2023-11-25, ly_last = 2023-11-09.
  - Closest to ly_target: 2023-11-25 (exact), value = 178.
  - Closest to ly_last: 2023-11-11 (2 days off), value = 88.
  - ratio = 178/88 ≈ 2.0227, within [0.25, 4.0].
  - pred = 55 * (178/88) = 111.25.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def find_closest_row(df, anchor):
    """Find the row in df whose date is closest to anchor.
    Tie-break: earlier date wins. Returns (index, date, value) or (None, None, None)."""
    if len(df) == 0:
        return None, None, None
    diffs = (df["date"] - anchor).abs()
    min_diff = diffs.min()
    # Among rows with minimum difference, pick the earliest date (df is sorted)
    mask = diffs == min_diff
    candidates = df[mask]
    row = candidates.iloc[0]
    return row.name, row["date"], float(row["admissions"])


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations published by issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Fallback: empty history
    if len(df) == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_val = float(df["admissions"].iloc[-1])

        if not np.isfinite(last_val):
            prediction = 0.0
        else:
            gap_days = (target_end_date - last_date).days

            if gap_days <= 28:
                # Short-lag branch: seasonal growth scaling
                ly_target = target_end_date - pd.Timedelta(days=364)
                ly_last = last_date - pd.Timedelta(days=364)

                # Find closest row to ly_target
                _, dt_target, val_target = find_closest_row(df, ly_target)
                # Find closest row to ly_last
                _, dt_last, val_last = find_closest_row(df, ly_last)

                # Check if either row is missing or more than 28 days from anchor
                valid = True
                if (
                    dt_target is None
                    or val_target is None
                    or not np.isfinite(val_target)
                ):
                    valid = False
                elif abs((dt_target - ly_target).days) > 28:
                    valid = False
                if dt_last is None or val_last is None or not np.isfinite(val_last):
                    valid = False
                elif abs((dt_last - ly_last).days) > 28:
                    valid = False

                if not valid:
                    prediction = last_val
                elif last_val == 0:
                    prediction = 0.0
                elif val_last > 0:
                    ratio = val_target / val_last
                    if 0.25 <= ratio <= 4.0:
                        prediction = last_val * ratio
                    else:
                        prediction = last_val
                else:
                    # ly_last value <= 0
                    prediction = last_val
            else:
                # Long-lag branch: geometric-mean seasonal blend (unchanged from parent)
                target_last_year = target_end_date - pd.Timedelta(days=364)
                _, dt_seasonal, seasonal_val = find_closest_row(df, target_last_year)

                if (
                    dt_seasonal is None
                    or seasonal_val is None
                    or not np.isfinite(seasonal_val)
                ):
                    prediction = last_val
                else:
                    if seasonal_val > 0 and last_val > 0:
                        prediction = math.sqrt(seasonal_val * last_val)
                    elif seasonal_val > 0 or last_val > 0:
                        prediction = max(seasonal_val, last_val)
                    else:
                        prediction = 0.0

    # Clamp to nonnegative finite
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
