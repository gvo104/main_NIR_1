"""
Peak-ratio season intensity for long-lag in weekly NY influenza admissions forecasting.

Mechanism:
  - If gap <= 28 days (short-lag branch): Geometric mean of seasonal-ratio and persistence (same as parent).
  - If gap > 28 days (long-lag branch):
    1. target_last_year = target_end_date - 364 days; find closest observation -> seasonal_naive.
    2. Current season window: all observations with date > (last_date - 40*7 days).
       current_peak = max(admissions) in this window. Fallback to last_val if empty.
    3. Last-year season window: all observations with date > (last_date - 40*7 - 364) and date <= (last_date - 364).
       last_year_peak = max(admissions) in this window. Fallback to 1.0 if not found or 0.
    4. peak_ratio = current_peak / last_year_peak, clipped to [0.25, 4.0].
    5. phase_ratio = sqrt(peak_ratio).
    6. ratio_forecast = seasonal_naive * phase_ratio.
    7. prediction = sqrt(max(seasonal_naive, 0) * max(ratio_forecast, 0)).
    8. If nonfinite, fall back to seasonal_naive, then last_val, then 0.

Applicability:
  - Short gaps (<= 28 days): Same as parent, hedges between seasonal trajectory and most recent level.
  - Long gaps (> 28 days): Uses peak-to-peak intensity ratio instead of single-observation phase ratio.
    This is more robust because the last observation may be past the seasonal peak (in decline),
    making a single-point ratio biased. Comparing seasonal peaks gives a more representative
    intensity measure for the current season relative to last year.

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
        # Long-lag branch: peak-ratio season intensity
        # Step 1: seasonal naive from last year
        target_last_year = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_last_year).abs()
        idx = diffs.idxmin()
        seasonal_naive = float(df["admissions"].iloc[idx])

        # Step 2: current season window (last 40 weeks from last_date)
        current_window_start = last_date - pd.Timedelta(days=40 * 7)
        current_mask = df["date"] > current_window_start
        current_window = df[current_mask]

        if not current_window.empty:
            current_peak = float(current_window["admissions"].max())
        else:
            current_peak = last_val

        # Step 3: last-year season window
        # date > (last_date - 40*7 - 364) and date <= (last_date - 364)
        last_year_window_start = last_date - pd.Timedelta(days=40 * 7 + 364)
        last_year_window_end = last_date - pd.Timedelta(days=364)
        last_year_mask = (df["date"] > last_year_window_start) & (
            df["date"] <= last_year_window_end
        )
        last_year_window = df[last_year_mask]

        if not last_year_window.empty:
            last_year_peak = float(last_year_window["admissions"].max())
            if last_year_peak <= 0:
                last_year_peak = 1.0
        else:
            last_year_peak = 1.0

        # Step 4: peak ratio, clipped
        peak_ratio = current_peak / last_year_peak
        peak_ratio = min(max(peak_ratio, 0.25), 4.0)

        # Step 5: phase_ratio = sqrt of clipped peak ratio
        phase_ratio = math.sqrt(peak_ratio)

        # Step 6: ratio forecast
        ratio_forecast = seasonal_naive * phase_ratio

        # Step 7: geometric mean blend
        prediction = math.sqrt(max(seasonal_naive, 0.0) * max(ratio_forecast, 0.0))

        # Step 8: fallback for nonfinite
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
