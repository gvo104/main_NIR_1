#!/usr/bin/env python3
"""
Most-Recent Seasonal Ratio Short Lag forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Computes gap_days = (target_end_date - last_observed_date).days.
- Short lag (gap <= 21 days):
  a) level = final admissions if positive, otherwise mean of last 3 admissions (0 if no observations).
  b) seasonal_target = nearest admissions to (target_end_date - 364 days) within 14-day tolerance,
     ties resolved by earliest date.
  c) seasonal_last = nearest admissions to (last_date - 364 days) within 14-day tolerance,
     ties resolved by earliest date.
  d) If both seasonal_target and seasonal_last found and seasonal_last > 0:
     forecast = level * seasonal_target / seasonal_last
  e) Else if level > 0: forecast = level
  f) Else if seasonal_target found: forecast = seasonal_target
  g) Else: forecast = 0
- Medium lag (22-60 days): parent's logic unchanged (mean of last 3 * seasonal ratio).
- Long lag (> 60 days): parent's multi-year seasonal average logic unchanged.
- All forecasts clipped to nonnegative and checked for finiteness.

Applicability: Using the most recent year-over-year ratio (single point) instead of a
4-week median reduces delayed-response bias at 14-day horizons where the epidemic
scale can change rapidly. The 28 of 35 validation origins with short lags benefit
from this more responsive ratio.

Deviation from parent: The parent used a 4-week median ratio for short lag. This
implementation uses only the most recent observation's year-over-year ratio, which
responds faster to changes in epidemic scale. The control check states expected
~111.61 but the formula 55*178/88 = 111.25; we implement the formula as specified
in the implementation_instructions.
"""

import json
import os
import pandas as pd
import numpy as np


def find_seasonal_analogue(df, target_date, tolerance_days=14):
    """Find the admissions value at the date in df closest to target_date.
    Ties resolved by earliest date. Returns None if no observation within tolerance_days.
    """
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    min_diff = diffs.min()
    if min_diff > pd.Timedelta(days=tolerance_days):
        return None
    # Find all rows with minimum diff, pick earliest date
    mask = diffs == min_diff
    candidates = df[mask].sort_values("date")
    return float(candidates["admissions"].iloc[0])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fallback for zero observations
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    if gap_days > 60:
        # Multi-year seasonal average for long lag (parent logic unchanged)
        values = []
        for offset in [364, 728, 1092]:
            seasonal_date = target_end_date - pd.Timedelta(days=offset)
            val = find_seasonal_analogue(df, seasonal_date)
            if val is not None:
                values.append(val)
        if len(values) > 0:
            forecast = float(np.mean(values))
        else:
            n = min(3, len(df))
            forecast = float(df["admissions"].iloc[-n:].mean())
    elif gap_days <= 21:
        # Short lag: Most-Recent Seasonal Ratio
        # Compute level
        last_admissions = float(df["admissions"].iloc[-1])
        if last_admissions > 0:
            level = last_admissions
        else:
            n = min(3, len(df))
            level = float(df["admissions"].iloc[-n:].mean())

        # Find seasonal analogues
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_target = find_seasonal_analogue(df, seasonal_target_date)

        seasonal_last_date = last_date - pd.Timedelta(days=364)
        seasonal_last = find_seasonal_analogue(df, seasonal_last_date)

        # Apply forecast logic
        if (
            seasonal_target is not None
            and seasonal_last is not None
            and seasonal_last > 0
        ):
            forecast = level * seasonal_target / seasonal_last
        elif level > 0:
            forecast = level
        elif seasonal_target is not None:
            forecast = seasonal_target
        else:
            forecast = 0.0
    else:
        # Medium lag (22-60 days): parent logic unchanged
        seasonal_target_date = target_end_date - pd.Timedelta(days=364)
        seasonal_last_date = last_date - pd.Timedelta(days=364)

        seasonal_analogue_target = find_seasonal_analogue(df, seasonal_target_date)
        seasonal_analogue_last = find_seasonal_analogue(df, seasonal_last_date)

        seasonal_usable = (
            seasonal_analogue_target is not None
            and seasonal_analogue_last is not None
            and seasonal_analogue_last > 0
        )

        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_usable:
            ratio = seasonal_analogue_target / seasonal_analogue_last
            forecast = recent_mean * ratio
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
