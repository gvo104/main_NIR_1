"""
Ratio-trend extrapolation for short-lag weekly NY influenza admissions forecasting.

Mechanism:
  - If gap_days <= 28 (short-lag branch):
    1. target_last_year = target_end_date - 364 days; find closest observation -> seasonal_val.
    2. For each of the last K=4 weeks in history, compute date_i - 364 days, find closest
       observation -> last_year_i. Compute ratio_i = admissions_i / last_year_i (skip if last_year_i <= 0).
    3. If >= 2 valid ratios: assign t=0,1,2,... chronologically, fit OLS line ratio(t)=a+b*t,
       extrapolate to t_target = (target_end_date - last_date).days/7 + t_last.
       Clip ratio_target to [0.1, 5.0].
    4. If < 2 valid ratios: fall back to single-point ratio = last_val / recent_last_year (clipped [0.1, 5.0]).
    5. seasonal_ratio_pred = seasonal_val * ratio_target.
    6. persistence = last_val.
    7. prediction = sqrt(max(seasonal_ratio_pred, 0) * max(persistence, 1.0)).
    8. Clamp to max(0, prediction). If nonfinite, fall back to last_val, then 0.
  - If gap_days > 28 (long-lag branch): use parent's phase-ratio adjustment unchanged.

Applicability:
  - When the YoY ratio is trending (season accelerating/decelerating relative to last year),
    the constant-ratio assumption under/over-predicts. Trend extrapolation captures this dynamic.
  - The long-lag branch is unchanged from the parent.

Deviation from plan: None. Implementation follows the direction exactly.
"""

import json
import math
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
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
        # Short-lag branch: ratio-trend extrapolation
        target_last_year = target_end_date - pd.Timedelta(days=364)

        # Find observation closest to target_last_year
        diffs_seasonal = (df["date"] - target_last_year).abs()
        idx_seasonal = diffs_seasonal.idxmin()
        seasonal_val = float(df["admissions"].iloc[idx_seasonal])

        # Compute YoY ratios for last K=4 weeks
        K = 4
        n = len(df)
        ratios = []

        for offset in range(
            K, 0, -1
        ):  # offsets K, K-1, ..., 1 -> indices -K, -K+1, ..., -1
            idx = n - offset
            if idx < 0:
                continue
            date_i = df["date"].iloc[idx]
            adm_i = float(df["admissions"].iloc[idx])
            last_year_date = date_i - pd.Timedelta(days=364)
            diffs_i = (df["date"] - last_year_date).abs()
            idx_ly = diffs_i.idxmin()
            last_year_i = float(df["admissions"].iloc[idx_ly])
            if last_year_i > 0:
                ratios.append(adm_i / last_year_i)

        if len(ratios) >= 2:
            # Fit OLS line: ratio = a + b*t
            t = np.arange(len(ratios), dtype=float)
            coeffs = np.polyfit(t, ratios, 1)
            b_slope = coeffs[0]
            a_intercept = coeffs[1]
            t_last = t[-1]
            t_target = (target_end_date - last_date).days / 7.0 + t_last
            ratio_target = a_intercept + b_slope * t_target
            ratio_target = max(0.1, min(5.0, ratio_target))
        else:
            # Fallback: single-point ratio
            last_obs_last_year = last_date - pd.Timedelta(days=364)
            diffs_recent = (df["date"] - last_obs_last_year).abs()
            idx_recent = diffs_recent.idxmin()
            recent_last_year = float(df["admissions"].iloc[idx_recent])
            if recent_last_year > 0:
                ratio_target = last_val / recent_last_year
                ratio_target = max(0.1, min(5.0, ratio_target))
            else:
                ratio_target = 1.0

        seasonal_ratio_pred = seasonal_val * ratio_target
        persistence = last_val
        prediction = (max(seasonal_ratio_pred, 0.0) * max(persistence, 1.0)) ** 0.5

        if not math.isfinite(prediction):
            prediction = last_val
        if not math.isfinite(prediction):
            prediction = 0.0

    else:
        # Long-lag branch: phase-ratio adjustment (unchanged from parent)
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

        if not math.isfinite(prediction):
            prediction = seasonal_naive
        if not math.isfinite(prediction):
            prediction = last_val
        if not math.isfinite(prediction):
            prediction = 0.0

    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
