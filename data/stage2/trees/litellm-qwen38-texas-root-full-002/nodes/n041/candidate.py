#!/usr/bin/env python3
"""
Distance-weighted multi-analogue seasonal anchor for weekly Texas influenza hospital admissions.

Mechanism:
- Instead of selecting a single nearest prior-year row as the seasonal anchor, we compute
  a distance-weighted average of ALL prior-year rows within ±21 days of the anchor date.
  Weight for each row = 1.0 / (1.0 + abs(date_diff_days)).
- This reduces sensitivity to date misalignment when the prior-year season changes rapidly
  near the target date (e.g., 2023-11-11=427 vs 2023-11-25=534, a 25% change over 2 weeks).
- The ratio (latest_admission / recent_anchor) scales the target anchor to account for
  year-over-year level shifts.
- If ratio is out of [0.1, 5.0] or recent_anchor is zero/non-finite, use target_anchor directly.
- Fallback: if no prior-year rows found at ±21 days, expand to ±35. If still none,
  use median of all admissions. Clip final prediction to 0.

Check trace (short_lag case):
  target_end_date = 2024-11-23
  target_ref_date = 2024-11-23 - 365 = 2023-11-23
  Rows within ±21 days of 2023-11-23 (window 2023-11-02 to 2023-12-14):
    2023-11-25: diff=2, weight=1/3, admissions=534
    2023-11-11: diff=12, weight=1/13, admissions=427
    (possibly other rows in window)
  target_anchor = (534*(1/3) + 427*(1/13) + ...) / ((1/3) + (1/13) + ...)
  With just these two: (178 + 32.85) / (0.3333 + 0.0769) = 210.85 / 0.4103 ≈ 514

  last_date = 2024-11-09, latest_admission = 182
  recent_ref_date = 2024-11-09 - 365 = 2023-11-09
  Rows within ±21 days of 2023-11-09 (window 2023-10-19 to 2023-11-30):
    2023-11-11: diff=2, weight=1/3
    2023-11-25: diff=16, weight=1/17
    (possibly others)
  recent_anchor = weighted average of those rows

  ratio = 182 / recent_anchor (expected in [0.1, 5.0])
  prediction = target_anchor * ratio
"""

import json
import os
import numpy as np
import pandas as pd


def weighted_anchor(df, ref_date, tolerance_days=21):
    """
    Compute distance-weighted average of admissions for rows within tolerance_days of ref_date.
    Weight = 1.0 / (1.0 + abs(date_diff_days)) for each row.
    Returns None if no rows found in the window.
    """
    mask = (df["date"] >= ref_date - pd.Timedelta(days=tolerance_days)) & (
        df["date"] <= ref_date + pd.Timedelta(days=tolerance_days)
    )
    window = df[mask]

    if window.empty:
        return None

    date_diffs = (window["date"] - ref_date).abs().dt.total_seconds() / 86400.0
    weights = 1.0 / (1.0 + date_diffs.values.astype(float))
    values = window["admissions"].values.astype(float)

    total_weight = weights.sum()
    if total_weight == 0:
        return None

    return float(np.average(values, weights=weights))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 2: Compute target_ref_date = target_end_date - 365 days
        target_ref_date = target_end_date - pd.Timedelta(days=365)

        # Step 3: Find target_anchor with distance-weighted average
        target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=21)
        if target_anchor is None:
            target_anchor = weighted_anchor(df, target_ref_date, tolerance_days=35)
        if target_anchor is None:
            # Fallback: median of all admissions
            prediction = float(df["admissions"].median())
            prediction = max(0.0, prediction)
            os.makedirs("./working", exist_ok=True)
            with open("./working/prediction.json", "w") as f:
                json.dump({"prediction": prediction}, f)
            return

        # Step 5: Compute recent_anchor
        recent_ref_date = last_date - pd.Timedelta(days=365)
        recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=21)
        if recent_anchor is None:
            recent_anchor = weighted_anchor(df, recent_ref_date, tolerance_days=35)

        # Steps 6-8: Compute prediction using ratio
        if (
            recent_anchor is not None
            and recent_anchor > 0
            and np.isfinite(recent_anchor)
        ):
            ratio = latest_admission / recent_anchor
            if np.isfinite(ratio) and 0.1 <= ratio <= 5.0:
                prediction = target_anchor * ratio
            else:
                prediction = target_anchor
        else:
            # recent_anchor is zero, None, or non-finite: use target_anchor directly
            prediction = target_anchor

        # Step 9: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
