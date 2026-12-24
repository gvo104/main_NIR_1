"""
Scaled seasonal analogue for long-lag; damped recent trend for short lag.

Mechanism:
- Short-lag (lag_days <= 60): prediction = last_val + 0.5 * max(0, last_val - prev_val).
  This captures seasonal onset (positive week-over-week change) while damping noise.
  If only one row exists, use that value. If no rows, prediction = 0.
- Long-lag (lag_days > 60):
  (1) anchor = target_end_date - 364 days. Find the single nearest row to anchor
      within 28 days (use its value as base).
  (2) Compute scale: find the 364-day analogue of the last observation
      (last_date - 364 days, nearest row within 28 days). If found and its value > 0,
      ratio = last_val / analogue_val, clipped to [0.5, 2.0]. Otherwise ratio = 1.0.
  (3) forecast = base * ratio.
  Fallbacks: if no row within 28 days of anchor, expand to 42 days; if still none,
  use median of all admissions in the target month of the previous year; if none,
  median of all admissions; if empty, 0.0.

Deviation from parent: Replaces centered median with a single-point 364-day anchor
scaled by the ratio of the last observation to its own 364-day analogue. This
captures relative seasonal intensity: when this year's season is stronger than
last year's at the same calendar point, the target should be proportionally higher.

Control check:
- target_end_date: 2024-11-16, last row: 2024-04-27 (163)
- lag_days = (2024-11-16 - 2024-04-27).days = 203 > 60 → long-lag branch
- anchor = 2024-11-16 - 364d = 2023-11-18, nearest row: 2023-11-18 → base = 123
- Last obs 364d analogue: 2024-04-27 - 364d = 2023-04-29, nearest row: 2023-04-29 → 37
- ratio = 163/37 ≈ 4.4 → clipped to 2.0
- forecast = 123 * 2.0 = 246.0
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_value(dates, values, target_date, max_days):
    """Find the value of the single nearest row to target_date within max_days.
    Returns the value as float, or None if no row is within max_days."""
    date_diff = (dates - target_date).abs()
    mask = date_diff <= pd.Timedelta(days=max_days)
    if mask.any():
        candidates = np.where(mask.values)[0]
        # Pick the candidate with minimum absolute date difference
        min_idx = candidates[np.argmin([date_diff.iloc[i] for i in candidates])]
        return float(values[min_idx])
    return None


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = dates.iloc[-1]
        last_val = float(values[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: damped recent trend
            if len(df) >= 2:
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: scaled seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)

            # Step 1: Find base (nearest row to anchor within 28 days)
            base = find_nearest_value(dates, values, anchor, 28)

            # Fallback: expand to 42 days
            if base is None:
                base = find_nearest_value(dates, values, anchor, 42)

            # Fallback: median of admissions in target month of previous year
            if base is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    base = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if base is None:
                base = float(np.median(values))

            # Fallback: 0
            if base is None:
                base = 0.0

            # Step 2: Compute scale ratio from last observation's 364-day analogue
            ratio = 1.0
            last_analogue_date = last_date - pd.Timedelta(days=364)
            last_analogue_val = find_nearest_value(
                dates, values, last_analogue_date, 28
            )

            if last_analogue_val is not None and last_analogue_val > 0:
                ratio = last_val / last_analogue_val
                ratio = max(0.5, min(2.0, ratio))

            # Step 3: forecast = base * ratio
            forecast = base * ratio

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
