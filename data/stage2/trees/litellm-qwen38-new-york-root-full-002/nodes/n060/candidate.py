"""
Short-lag seasonal ramp blend: enhances parent persistence with a 50/50 blend
with the 364-day analogue when the latest week shows a seasonal ramp-up pattern.

Mechanism:
- Read ./input/task.json for issue_date and target_end_date.
- Read ./input/history.csv, keep rows with date <= issue_date, sort by date.
- If no rows remain, prediction = 0.
- Compute lag_days = (target_end_date - last_observed_date).days.
- Short-lag (lag_days <= 60):
  - If len(df) >= 2 and last_value < 30 and second_last_value < 30:
    prediction = (last_value + second_last_value) / 2.0
  - Else if len(df) >= 2, 30 <= last < 100, second_last < 30,
    last >= 2 * second_last, and a 364-day analogue A exists within 14 days
    (then 28 days) of target_end_date - 364, and A > 1.5 * last:
    prediction = 0.5 * (last + A)
  - Else: prediction = last_value (persistence)
- Long-lag (lag_days > 60): unscaled 364-day calendar analogue (unchanged from parent).
- Fallbacks: median admissions in target month of previous year; median of all; 0.
- Final clamp to >= 0, replace non-finite with 0.

Rationale: When the latest week jumps from a low prior week (seasonal onset)
and the prior-year target week is much higher, blending with the 364-day
analogue captures the seasonal ramp that pure persistence would discard.
The trigger conditions (30 <= last < 100, second_last < 30, last >= 2*second_last)
ensure we only blend when there is clear evidence of an upward jump from a
quiet baseline, and A > 1.5*last ensures the prior-year signal is meaningfully
stronger than the current level.
"""

import json
import os
import numpy as np
import pandas as pd


def find_364_analogue(df, target_end_date):
    """Find the closest 364-day calendar analogue within 14 then 28 days."""
    anchor = target_end_date - pd.Timedelta(days=364)
    date_diff = (df["date"] - anchor).abs()

    # Try within ±14 days first
    mask_14 = date_diff <= pd.Timedelta(days=14)
    if mask_14.any():
        candidates = df[mask_14].copy()
        candidates["diff"] = (candidates["date"] - anchor).abs()
        closest_idx = candidates["diff"].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    # Try within ±28 days
    mask_28 = date_diff <= pd.Timedelta(days=28)
    if mask_28.any():
        candidates = df[mask_28].copy()
        candidates["diff"] = (candidates["date"] - anchor).abs()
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
            # SHORT-LAG
            if len(df) >= 2:
                second_last_val = float(values[-2])

                # Rule 1: low-value averaging (both below 30)
                if last_val < 30 and second_last_val < 30:
                    prediction = (last_val + second_last_val) / 2.0
                # Rule 2: seasonal ramp blend
                elif (
                    30 <= last_val < 100
                    and second_last_val < 30
                    and last_val >= 2 * second_last_val
                ):
                    A = find_364_analogue(df, target_end_date)
                    if A is not None and A > 1.5 * last_val:
                        prediction = 0.5 * (last_val + A)
                    else:
                        prediction = last_val
                else:
                    # Default: persistence
                    prediction = last_val
            else:
                prediction = last_val
        else:
            # LONG-LAG: unscaled 364-day calendar analogue
            A = find_364_analogue(df, target_end_date)
            if A is not None:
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
