

```python
"""
Seasonal-ratio adjusted forecast for short-lag origins in weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): Apply a seasonal ratio to capture week-over-week
  seasonal acceleration. Find the observation closest to (last_obs_date - 364 days)
  as last_year_recent, and the observation closest to (target_end_date - 364 days)
  as last_year_target. If both are within 21 days of their anchors and last_year_recent > 0,
  compute ratio = last_obs_value / last_year_recent and prediction = ratio * last_year_target.
  This captures the expected seasonal increase between the last observed week and the
  target week, as seen in the same period last year.

- Long-lag (target_lag_days > 14): Convex blend of the recent level (last observation)
  and the annual analogue (closest observation to target_end_date - 364 days),
  with weights 0.6 (recent) and 0.4 (analogue).

Fallbacks:
- Short-lag: if either anchor is more than 21 days off, or ratio > 5 or ratio < 0.2,
  fall back to pure persistence (last observation value).
- Long-lag: if n_rows < 53 or the closest analogue is more than 21 days from the
  target analogue date, fall back to persistence.
- Safety: if prediction is not finite or negative, use median of all observations.

Deviation from parent: The parent used pure persistence for short-lag origins.
This version applies a seasonal ratio to account for the typical week-over-week
increase during the rising phase of flu season (Oct-Dec), reducing systematic
under-prediction.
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
        # Short-lag: seasonal-ratio adjusted forecast
        # Anchor 1: closest observation to (last_obs_date - 364 days)
        anchor1 = last_obs_date - pd.Timedelta(days=364)
        date_diffs1 = (df["date"] - anchor1).abs()
        min_diff_idx1 = int(date_diffs1.idxmin())
        min_diff_days1 = int(date_diffs1.iloc[min_diff_idx1].days)
        last_year_recent = float(df.loc[min_diff_idx1, "admissions"])

        # Anchor 2: closest observation to (target_end_date - 364 days)
        anchor2 = target_end_date - pd.Timedelta(days=364)
        date_diffs2 = (df["date"] - anchor2).abs()
        min_diff_idx2 = int(date_diffs2.idxmin())
        min_diff_days2 = int(date_diffs2.iloc[min_diff_idx2].days)
        last_year_target = float(df.loc[min_diff_idx2, "admissions"])

        # Check conditions for using the seasonal ratio
        if (min_diff_days1 <= 21 and min_diff_days2 <= 21 and last_year_recent > 0):
            ratio = last_obs_value / last_year_recent
            if 0.2 <= ratio <= 5.0:
                prediction = ratio * last_year_target
            else:
                # Ratio out of reasonable range, fall back to persistence
                prediction = last_obs_value
        else:
            # Anchors too far off or zero denominator, fall back to persistence
            prediction = last_obs_value
    else:
        # Long-lag: damped seasonal blend (parent logic)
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
                prediction = 0.6 * recent_level + 0.4 * analogue_value

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```