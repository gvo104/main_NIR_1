"""
Seasonal-phase-aware long-lag blend for weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Seasonal-ratio adjusted forecast (same as parent).
  Find the observation closest to (last_obs_date - 364 days) as last_year_recent,
  and the observation closest to (target_end_date - 364 days) as last_year_target.
  If both are within 21 days of their anchors and last_year_recent > 0,
  compute ratio = last_obs_value / last_year_recent and prediction = ratio * last_year_target.
  Fallback: if ratio out of [0.2, 5.0] or anchors too far, use persistence.

- Long-lag (target_lag_days > 14): Seasonal-phase-aware convex blend.
  Determine target_phase from target_end_date month:
    - peak if month in {10, 11, 12, 1, 2, 3}
    - off otherwise
  Determine obs_phase from last_obs_date month:
    - off if month in {4, 5, 6, 7, 8, 9}
    - peak otherwise
  If target_phase == 'peak' and obs_phase == 'off' (phase mismatch):
    weight_recent = 0.3, weight_analogue = 0.7
  Otherwise:
    weight_recent = 0.6, weight_analogue = 0.4
  Analogue = closest observation to (target_end_date - 364 days).
  prediction = weight_recent * last_obs_value + weight_analogue * analogue_value.
  Fallback: if n_rows < 53 or analogue more than 21 days off, use persistence.

- Safety: if prediction not finite or negative, use median of all observations.

Deviation from parent: The long-lag branch now uses phase-aware weights.
When the target is in peak flu season but the last observation is from the
off-season, the recent level is a poor predictor of peak values. Increasing
the analogue weight from 0.4 to 0.7 in this scenario should reduce systematic
under-prediction on the long-lag origins.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        # Short-lag: seasonal-ratio adjusted forecast (unchanged from parent)
        anchor1 = last_obs_date - pd.Timedelta(days=364)
        date_diffs1 = (df["date"] - anchor1).abs()
        min_diff_idx1 = int(date_diffs1.idxmin())
        min_diff_days1 = int(date_diffs1.iloc[min_diff_idx1].days)
        last_year_recent = float(df.loc[min_diff_idx1, "admissions"])

        anchor2 = target_end_date - pd.Timedelta(days=364)
        date_diffs2 = (df["date"] - anchor2).abs()
        min_diff_idx2 = int(date_diffs2.idxmin())
        min_diff_days2 = int(date_diffs2.iloc[min_diff_idx2].days)
        last_year_target = float(df.loc[min_diff_idx2, "admissions"])

        if min_diff_days1 <= 21 and min_diff_days2 <= 21 and last_year_recent > 0:
            ratio = last_obs_value / last_year_recent
            if 0.2 <= ratio <= 5.0:
                prediction = ratio * last_year_target
            else:
                prediction = last_obs_value
        else:
            prediction = last_obs_value
    else:
        # Long-lag: seasonal-phase-aware blend
        if n_rows < 53:
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])

                # Determine seasonal phases
                target_month = target_end_date.month
                obs_month = last_obs_date.month

                target_phase = (
                    "peak" if target_month in (10, 11, 12, 1, 2, 3) else "off"
                )
                obs_phase = "off" if obs_month in (4, 5, 6, 7, 8, 9) else "peak"

                if target_phase == "peak" and obs_phase == "off":
                    weight_recent = 0.3
                    weight_analogue = 0.7
                else:
                    weight_recent = 0.6
                    weight_analogue = 0.4

                prediction = (
                    weight_recent * last_obs_value + weight_analogue * analogue_value
                )

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
