"""
YoY ratio-scaled seasonal forecast for weekly Florida influenza hospital
admissions.

Mechanism:
- Compute gap = (target_end_date - last_date).days.
- If gap > 60 (long-lag):
  - Find the nearest history row to (target_end_date - 364 days) within 42 days.
  - If found: prediction = 0.3 * last_value + 0.7 * analogue_value.
  - If not found: prediction = last_value (persistence fallback).
- If gap <= 60 (short-lag):
  - Find last_analogue: nearest history row to (last_date - 364 days) within 21 days.
  - Find target_analogue: nearest history row to (target_end_date - 364 days) within 21 days.
  - If both found and last_analogue_val >= 10:
    - ratio = last_value / last_analogue_val
    - If 0.2 <= ratio <= 5.0: prediction = target_analogue_val * ratio
    - Else: prediction = last_value
  - Else: prediction = last_value (persistence fallback).
- Clamp to >= 0.

Rationale: During the rising phase of the flu season, the last observed value
underestimates the target because the epidemic is accelerating week-over-week.
Scaling the target's annual analogue by the ratio of the last value to its own
annual analogue captures both the seasonal level and the current year's relative
intensity, producing a forecast that adapts to the epidemic trajectory rather
than assuming flat levels.

Deviation from parent: The parent used pure persistence for short-lag and a
window-average analogue with 0.5/0.5 blend for long-lag. This implementation
uses the ratio-scaled approach for short-lag and a single-point nearest analogue
with 0.3/0.7 blend for long-lag, as specified by the planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_analogue(df, center_date, max_days=21):
    """Find the nearest history row to center_date within max_days.

    Returns the admissions value if a row is found within max_days, else None.
    """
    date_diffs = (df["date"] - center_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs[idx].days
    if min_diff_days <= max_days:
        return float(df.iloc[idx]["admissions"])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback: if history has fewer than 2 rows, use the single value
    if len(df) < 2:
        prediction = max(0.0, float(df.iloc[0]["admissions"]))
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": prediction}, f)
        return

    # Get last observation
    last_date = df.iloc[-1]["date"]
    last_value = float(df.iloc[-1]["admissions"])

    # Compute gap in calendar days
    gap = (target_end_date - last_date).days

    if gap > 60:
        # Long lag: single-point nearest analogue with 0.3/0.7 blend
        analogue_center = target_end_date - pd.Timedelta(days=364)
        analogue_value = find_nearest_analogue(df, analogue_center, max_days=42)

        if analogue_value is not None:
            prediction = 0.3 * last_value + 0.7 * analogue_value
        else:
            prediction = last_value
    else:
        # Short lag: ratio-scaled seasonal forecast
        last_analogue_center = last_date - pd.Timedelta(days=364)
        target_analogue_center = target_end_date - pd.Timedelta(days=364)

        last_analogue_val = find_nearest_analogue(df, last_analogue_center, max_days=21)
        target_analogue_val = find_nearest_analogue(
            df, target_analogue_center, max_days=21
        )

        if (
            last_analogue_val is not None
            and target_analogue_val is not None
            and last_analogue_val >= 10
        ):
            ratio = last_value / last_analogue_val
            if 0.2 <= ratio <= 5.0:
                prediction = target_analogue_val * ratio
            else:
                prediction = last_value
        else:
            prediction = last_value

    # Ensure finite and nonnegative
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
