"""
Adaptive long-lag blend weight based on recent-analogue agreement for weekly Florida
influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation), unchanged from parent.
- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days), with
  adaptive analogue weight:
    * If relative_diff < 0.3 (agreement): weight_analogue = 0.5
    * If relative_diff >= 0.3 (disagreement): weight_analogue = 0.2
  where relative_diff = |recent_level - analogue_value| / max(recent_level, analogue_value, 1)

This reduces over-prediction on long-lag origins where the analogue is from a peak-season
week but the recent level is from a trough (or vice versa).

Fallbacks:
- If n_rows < 53 or the closest analogue observation is more than 21 days from the
  target analogue date, fall back to persistence (last observation).
- If prediction is not finite or negative, use the median of all observations.

Deviation from parent: The parent used a fixed 0.6/0.4 blend. This version adapts the
analogue weight downward (from 0.4 to 0.2) when recent and analogue values disagree
substantially, and slightly upward (from 0.4 to 0.5) when they agree, to better
handle different seasonal regimes.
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
        # Short-lag: use most recent observation (persistence)
        prediction = last_obs_value
    else:
        # Long-lag: adaptive seasonal blend
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = last_obs_value
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                # Fallback: no close analogue match
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value

                # Compute relative difference
                denom = max(recent_level, analogue_value, 1.0)
                relative_diff = abs(recent_level - analogue_value) / denom

                # Adaptive weight
                if relative_diff < 0.3:
                    weight_analogue = 0.5
                else:
                    weight_analogue = 0.2

                prediction = (
                    1.0 - weight_analogue
                ) * recent_level + weight_analogue * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
