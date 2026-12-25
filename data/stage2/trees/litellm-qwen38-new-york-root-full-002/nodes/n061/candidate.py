"""
Long-lag current-season severity nudge.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60): mean of last 2 when both below 30, else persistence.
- Long-lag (lag_days > 60):
  - Find A: closest value to target_end_date - 364 within 14 days, then 28 days.
  - Let L = last observed value, D = last observed date.
  - Find B: closest value to D - 364 within 14 days, then 28 days.
  - If B exists, B > 0, and L > 2 * B: predict 0.8 * A + 0.2 * L.
  - Otherwise: predict A.
  - Fallbacks: if B is missing or B == 0, use A; if L is non-finite, use A.
  - If A is missing, use parent fallbacks (median target-month previous-year, median all, 0).
- Final clamp to >= 0, replace non-finite with 0.

Rationale: When the last observed level is far above the same prior-year date,
the unscaled 364-day target analogue may understate a stronger current seasonal
regime. A 20% blend toward the last observed value under that condition should
reduce bias with limited risk in normal years.
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_value(df, anchor_date):
    """Find the closest admission value to anchor_date within 14 days, then 28 days."""
    date_diff = (df["date"] - anchor_date).abs()

    # Try within ±14 days first
    mask_14 = date_diff <= pd.Timedelta(days=14)
    if mask_14.any():
        candidates = df[mask_14].copy()
        candidates["diff"] = (candidates["date"] - anchor_date).abs()
        closest_idx = candidates["diff"].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Try within ±28 days
    mask_28 = date_diff <= pd.Timedelta(days=28)
    if mask_28.any():
        candidates = df[mask_28].copy()
        candidates["diff"] = (candidates["date"] - anchor_date).abs()
        closest_idx = candidates["diff"].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.to_datetime(task["issue_date"])
    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Keep only rows with date <= issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        dates = df["date"]
        values = df["admissions"].values.astype(float)
        last_date = dates.iloc[-1]
        last_val = float(values[-1])

        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: mean of last 2 when both below 30, else persistence
            if len(df) >= 2:
                second_last_val = float(values[-2])
                if last_val < 30 and second_last_val < 30:
                    prediction = (last_val + second_last_val) / 2.0
                else:
                    prediction = last_val
            else:
                prediction = last_val
        else:
            # LONG-LAG: 364-day calendar analogue with current-season severity nudge
            anchor = target_end_date - pd.Timedelta(days=364)

            # Find A: closest to target_end_date - 364
            A = find_closest_value(df, anchor)

            if A is not None:
                # Find B: closest to last_observed_date - 364
                B_anchor = last_date - pd.Timedelta(days=364)
                B = find_closest_value(df, B_anchor)

                # Apply nudge if current season is clearly more severe than prior year
                if (
                    B is not None
                    and B > 0
                    and np.isfinite(last_val)
                    and last_val > 2 * B
                ):
                    prediction = 0.8 * A + 0.2 * last_val
                else:
                    prediction = A
            else:
                # Fallback: median admissions in target month of previous year
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1

                mask_month_prev = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month_prev.any():
                    prediction = float(df.loc[mask_month_prev, "admissions"].median())
                else:
                    # Fallback: median of all admissions
                    prediction = float(np.median(values))

    # Clamp to nonnegative and ensure finite
    prediction = float(prediction)
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
