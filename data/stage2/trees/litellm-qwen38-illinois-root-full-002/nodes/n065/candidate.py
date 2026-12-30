"""
Analogue with year-over-year ratio correction and season-average scaling for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read history.csv and task.json.
2. Compute target_lag = (target_end_date - last_obs_date).days.
3. Find A = closest history value to (target_end_date - 365) within 42 days. If A is None, fall back to last_obs_value.
4. If target_lag <= 56: use single-week ratio logic.
   - Find B = closest history value to (last_obs_date - 365) within 42 days.
   - If B > 0: ratio = last_obs_value / B, clamped to [0.2, 5.0]; prediction = A * ratio.
   - Otherwise: prediction = A.
5. If target_lag > 56 (long-lag path): season-average ratio scaling.
   a. Current season window: [last_obs_date - 26 weeks, last_obs_date].
   b. current_mean = mean of admissions in this window (if window has 0 rows, use last_obs_value).
   c. Prior window: [last_obs_date - 26 weeks - 365 days, last_obs_date - 365 days].
   d. prior_mean = mean of admissions in prior window (if window has 0 rows, fall back to raw analogue A).
   e. If prior_mean > 0: season_ratio = current_mean / prior_mean, clamped to [0.3, 3.0]. prediction = A * season_ratio.
   f. If prior_mean == 0 or no prior data: prediction = A (raw analogue fallback).
   g. If current window has fewer than 4 rows, fall back to peak-to-peak (parent's logic).
6. Clamp to max(0, prediction); ensure finite.

Rationale: The parent's long-lag path uses season_ratio = current_peak / prior_peak. Peak is a single
order statistic and highly variable week-to-week. The mean over 26 weeks incorporates the full seasonal
trajectory and is less affected by one anomalous week, making it more robust for the 7 long-lag origins
where peak values can be noisy or the season shape differs.

Control check (sample n031):
- target_end_date = 2024-11-16, last_obs = 2024-04-27 (86 admissions)
- target_lag = 203 days > 56
- A: analogue_date = 2023-11-17, closest is 2023-11-18 (72), diff=1 day
- Current window: 2023-10-27 to 2024-04-27, current_mean = mean of all admissions in range
- Prior window: 2022-10-27 to 2023-04-27, prior_mean = mean of all admissions in range
- season_ratio = current_mean / prior_mean, clamped to [0.3, 3.0]
- prediction = 72 * season_ratio (positive, finite, differs from peak-based prediction)
"""

import json
import os

import numpy as np
import pandas as pd


def find_closest_analogue(df, target_date, max_days=42):
    """Find the row in df closest to target_date within max_days.
    Returns (value, date_diff_days) or (None, None) if no match."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx]), min_diff_days
    return None, None


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Step 3: Compute analogue for target
    analogue_date = target_end_date - pd.Timedelta(days=365)
    A, A_diff = find_closest_analogue(df, analogue_date, max_days=42)

    if A is None:
        # Fallback - no adequate analogue for target
        prediction = last_obs_value
    else:
        # Step 2: Compute target lag
        target_lag = (target_end_date - last_obs_date).days

        if target_lag <= 56:
            # Short-lag: single-week ratio
            last_analogue_date = last_obs_date - pd.Timedelta(days=365)
            B, B_diff = find_closest_analogue(df, last_analogue_date, max_days=42)

            if B is not None and B > 0:
                ratio = last_obs_value / B
                ratio = float(np.clip(ratio, 0.2, 5.0))
                prediction = A * ratio
            else:
                prediction = A
        else:
            # Long-lag: season-average ratio scaling
            # (a) Current season window: last 26 weeks of history
            window_start = last_obs_date - pd.Timedelta(weeks=26)
            window_end = last_obs_date

            # (b) current_mean = mean of admissions in current window
            current_window = df[
                (df["date"] >= window_start) & (df["date"] <= window_end)
            ]

            if len(current_window) < 4:
                # Fallback to peak-to-peak (parent's logic) if insufficient data
                if len(current_window) > 0:
                    current_peak = float(current_window["admissions"].max())
                else:
                    current_peak = last_obs_value

                prior_window_start = window_start - pd.Timedelta(days=365)
                prior_window_end = window_end - pd.Timedelta(days=365)

                prior_window = df[
                    (df["date"] >= prior_window_start)
                    & (df["date"] <= prior_window_end)
                ]
                if len(prior_window) > 0:
                    prior_peak = float(prior_window["admissions"].max())
                else:
                    prior_peak = 0.0

                if prior_peak > 0:
                    season_ratio = current_peak / prior_peak
                    season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                    prediction = A * season_ratio
                else:
                    prediction = A
            else:
                current_mean = float(current_window["admissions"].mean())

                # (c) Prior window: same calendar window shifted back 365 days
                prior_window_start = window_start - pd.Timedelta(days=365)
                prior_window_end = window_end - pd.Timedelta(days=365)

                # (d) prior_mean = mean of admissions in prior window
                prior_window = df[
                    (df["date"] >= prior_window_start)
                    & (df["date"] <= prior_window_end)
                ]

                if len(prior_window) > 0:
                    prior_mean = float(prior_window["admissions"].mean())
                else:
                    prior_mean = 0.0

                # (e) Apply season ratio
                if prior_mean > 0:
                    season_ratio = current_mean / prior_mean
                    season_ratio = float(np.clip(season_ratio, 0.3, 3.0))
                    prediction = A * season_ratio
                else:
                    # (f) Fallback: raw analogue
                    prediction = A

    # Clamp and ensure finite
    prediction = float(prediction)
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
