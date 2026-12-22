"""
Stabilized short-lag seasonal ratio with geometric mean persistence blend.

Mechanism:
  - If gap between last observed date and target_end_date <= 28 days (short-lag branch):
    1. target_last_year = target_end_date - 364 days
    2. seasonal_val = admissions closest to target_last_year
    3. recent_last_year = admissions closest to last_date - 364 days
    4. last_ratio = last_val / recent_last_year (or 1.0 if recent_last_year <= 0)
    5. prev_current = admissions closest to last_date - 7 days
    6. prev_last_year = admissions closest to (prev_current_date - 364 days)
    7. prev_ratio = prev_current / prev_last_year (if prev_last_year > 0)
    8. Build list [last_ratio, 1.0], append prev_ratio if available
    9. Clip each ratio to [0.25, 4.0]
    10. robust_ratio = median (average of middle two if even count)
    11. seasonal_pred = seasonal_val * robust_ratio
    12. prediction = sqrt(max(seasonal_pred, 0) * max(last_val, 1))
  - If gap > 28 days (long-lag branch): seasonal naive (value closest to target_end_date - 364 days).

Applicability:
  - Short gaps (<= 28 days): The median-based robust ratio shrinks noisy year-over-year
    ratios toward 1.0, reducing tail errors when last-year counts are low and the
    raw ratio is unstable. The geometric mean with persistence then provides a
    conservative blend.
  - Long gaps (> 28 days): Anchor to same calendar period last year (seasonal naive).

Deviation from parent: Replaces the raw last_ratio with a robust median of
[last_ratio, 1.0, prev_ratio] (clipped to [0.25, 4.0]), which stabilizes the
seasonal-ratio component against noisy single-week comparisons.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: stabilized seasonal ratio with geometric mean
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Find observation closest to last_date - 364 days
        last_obs_last_year = last_date - pd.Timedelta(days=364)
        diffs_recent = (df["date"] - last_obs_last_year).abs()
        idx_recent = diffs_recent.idxmin()
        recent_last_year = float(df["admissions"].iloc[idx_recent])

        # Compute last_ratio
        if recent_last_year > 0:
            last_ratio = last_val / recent_last_year
        else:
            last_ratio = 1.0

        # Compute prev_ratio
        prev_current_date = last_date - pd.Timedelta(days=7)
        diffs_prev = (df["date"] - prev_current_date).abs()
        idx_prev = diffs_prev.idxmin()
        prev_current = float(df["admissions"].iloc[idx_prev])
        prev_current_actual_date = df["date"].iloc[idx_prev]

        prev_last_year_date = prev_current_actual_date - pd.Timedelta(days=364)
        diffs_prev_ly = (df["date"] - prev_last_year_date).abs()
        idx_prev_ly = diffs_prev_ly.idxmin()
        prev_last_year = float(df["admissions"].iloc[idx_prev_ly])

        # Build ratio list with unit prior
        ratio_list = [last_ratio, 1.0]
        if prev_last_year > 0:
            prev_ratio = prev_current / prev_last_year
            ratio_list.append(prev_ratio)

        # Clip each ratio to [0.25, 4.0]
        ratio_list = [max(0.25, min(4.0, r)) for r in ratio_list]

        # Compute median (average of middle two if even count)
        ratio_list_sorted = sorted(ratio_list)
        n = len(ratio_list_sorted)
        if n % 2 == 1:
            robust_ratio = ratio_list_sorted[n // 2]
        else:
            robust_ratio = (
                ratio_list_sorted[n // 2 - 1] + ratio_list_sorted[n // 2]
            ) / 2.0

        # Seasonal prediction using robust ratio
        seasonal_pred = seasonal_val * robust_ratio

        # Geometric mean with persistence
        prediction = (max(seasonal_pred, 0.0) * max(last_val, 1.0)) ** 0.5
    else:
        # Long-lag branch: seasonal naive
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        prediction = float(df["admissions"].iloc[idx])

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = last_val if np.isfinite(last_val) else 0.0
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
