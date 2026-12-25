

```python
"""
Phase-ratio adjustment for long lag in weekly NY influenza admissions forecasting.

Mechanism:
  - If the gap between the last observed date and target_end_date is <= 28 days (short-lag branch):
    1. Compute target_last_year = target_end_date - 364 days.
    2. Find the observation closest to target_last_year; call its value seasonal_val.
    3. Compute last_obs_last_year = last_date - 364 days.
    4. Find the observation closest to last_obs_last_year; call its value recent_last_year.
    5. If recent_last_year > 0: seasonal_ratio_pred = seasonal_val * (last_val / recent_last_year).
       Else: seasonal_ratio_pred = last_val (persistence fallback).
    6. persistence = last_val.
    7. prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1)).
    8. Clamp to max(0, prediction).
  - If gap > 28 days (long-lag branch):
    1. target_last_year = target_end_date - 364 days.
    2. seasonal_naive = admissions closest to target_last_year; if missing, seasonal_naive = last_val.
    3. current_phase = last_val.
    4. phase_last_date = last_date - 364 days.
    5. phase_last_year = admissions closest to phase_last_date; if missing, phase_last_year = last_val.
    6. If phase_last_year > 0: raw_ratio = current_phase / phase_last_year, else raw_ratio = 1.
    7. clip_ratio = clip(raw_ratio, 0.25, 4.0); phase_ratio = sqrt(clip_ratio).
    8. ratio_forecast = seasonal_naive * phase_ratio.
    9. prediction = sqrt(max(seasonal_naive, 0) * max(ratio_forecast, 0)).
    10. If nonfinite, fall back to seasonal_naive, then last_val, then 0.

Applicability:
  - Short gaps (<= 28 days): Geometric mean of seasonal-ratio and persistence hedges between
    the seasonal trajectory shape and the most recent level.
  - Long gaps (> 28 days): The last observation is from a different seasonal phase. Instead of
    pure seasonal naive (which ignores current season intensity), we scale the last-year target
    by a sqrt-shrunk, clipped ratio of current phase to last-year phase, then geometrically blend
    with seasonal naive. This captures cases where the current season is much stronger or weaker
    than last year at a comparable phase.

Deviation from plan: None. The implementation follows the direction exactly.
"""

import json
import math
import os
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to observations available by issue_date (safety)
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    if df.empty:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag branch: geometric mean of seasonal-ratio and persistence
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

        if recent_last_year > 0:
            ratio = last_val / recent_last_year
            seasonal_ratio_pred = seasonal_val * ratio
        else:
            seasonal_ratio_pred = last_val

        persistence = last_val
        prediction = (max(seasonal_ratio_pred, 0.0) * max(persistence, 1.0)) ** 0.5
    else:
        # Long-lag branch: phase-ratio adjustment
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        current_phase = last_val

        phase_last_date = last_date - pd.Timedelta(days=364)
        diffs_phase = (df["date"] - phase_last_date).abs()
        idx_phase = diffs_phase.idxmin()
        phase_last_year = float(df["admissions"].iloc[idx_phase])

        if phase_last_year > 0:
            raw_ratio = current_phase / phase_last_year
        else:
            raw_ratio = 1.0

        clip_ratio = min(max(raw_ratio, 0.25), 4.0)
        phase_ratio = math.sqrt(clip_ratio)

        ratio_forecast = seasonal_naive * phase_ratio
        prediction = math.sqrt(max(seasonal_naive, 0.0) * max(ratio_forecast, 0.0))

        # Fallback for nonfinite
        if not math.isfinite(prediction):
            prediction = seasonal_naive
        if not math.isfinite(prediction):
            prediction = last_val
        if not math.isfinite(prediction):
            prediction = 0.0

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```