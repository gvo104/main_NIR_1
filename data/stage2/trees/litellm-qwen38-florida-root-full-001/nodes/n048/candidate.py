"""
Seasonal ratio-scaled analogue for long-lag forecasting of weekly Florida influenza
hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Pure persistence (last observation).
- Long-lag (target_lag_days > 14):
  1. Find observation closest to target_end_date - 364 days → analogue_value.
  2. Find observation closest to last_obs_date - 364 days → same_period_last_year.
  3. If same_period_last_year exists, is within 21 days of its target date, and > 0:
     - ratio = recent_level / same_period_last_year
     - damped_ratio = 1.0 + 0.3 * (ratio - 1.0)
     - scaled_analogue = analogue_value * damped_ratio
     - prediction = 0.6 * recent_level + 0.4 * scaled_analogue
  4. Fallback: if same_period_last_year is missing, zero, or > 21 days from its
     target date, fall back to the parent's adaptive blend (relative_diff threshold
     logic with weight 0.5 if agreement, 0.2 if disagreement).
  5. Safety: if prediction is not finite or negative, use median of all observations.

This adapts the annual analogue by scaling it with a damped inter-annual ratio,
capturing whether this year's season is running stronger or weaker than last year's.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)
    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])

    target_lag_days = (target_end_date - last_obs_date).days

    if target_lag_days <= 14:
        prediction = last_obs_value
    else:
        if n_rows < 53:
            prediction = last_obs_value
        else:
            # Find analogue: closest observation to target_end_date - 364 days
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            min_diff_days = int(date_diffs.iloc[min_diff_idx].days)

            if min_diff_days > 21:
                prediction = last_obs_value
            else:
                analogue_value = float(df.loc[min_diff_idx, "admissions"])
                recent_level = last_obs_value

                # Find same_period_last_year: closest observation to last_obs_date - 364 days
                same_period_date = last_obs_date - pd.Timedelta(days=364)
                sp_date_diffs = (df["date"] - same_period_date).abs()
                sp_min_diff_idx = int(sp_date_diffs.idxmin())
                sp_min_diff_days = int(sp_date_diffs.iloc[sp_min_diff_idx].days)
                same_period_last_year = float(df.loc[sp_min_diff_idx, "admissions"])

                if sp_min_diff_days <= 21 and same_period_last_year > 0:
                    # Ratio-scaled analogue
                    ratio = recent_level / same_period_last_year
                    damped_ratio = 1.0 + 0.3 * (ratio - 1.0)
                    scaled_analogue = analogue_value * damped_ratio
                    prediction = 0.6 * recent_level + 0.4 * scaled_analogue
                else:
                    # Fallback: parent's adaptive blend
                    denom = max(recent_level, analogue_value, 1.0)
                    relative_diff = abs(recent_level - analogue_value) / denom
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

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
