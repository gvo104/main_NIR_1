

```python
"""
Trend-augmented seasonal ratio forecast for weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14):
  1. Seasonal ratio: find observation closest to (last_obs_date - 364 days) as
     last_year_recent, and observation closest to (target_end_date - 364 days) as
     last_year_target. If both within 21 days and last_year_recent > 0, compute
     ratio = last_obs_value / last_year_recent, prediction_ratio = ratio * last_year_target.
     Guards: ratio must be in [0.2, 5.0], else fall back to persistence.
  2. 3-week trend: find observation closest to (last_obs_date - 21 days). If within
     14 days of that anchor, compute trend = (last_obs_value - obs_3wk_ago_value) / 3.0.
  3. Trend adjustment = 0.5 * trend, clipped to [-0.3 * prediction_ratio, 0.3 * prediction_ratio]
     to prevent over-correction.
  4. Final prediction = prediction_ratio + trend_adjustment.
  If obs_3wk_ago not found within 14 days, use prediction_ratio unchanged.

- Long-lag (target_lag_days > 14): Convex blend of recent level (last observation)
  and annual analogue (closest observation to target_end_date - 364 days),
  with weights 0.6 (recent) and 0.4 (analogue). If n_rows < 53 or analogue > 21 days off,
  fall back to persistence.

Safety: clamp prediction to [0, infinity]; if not finite, use median of all observations.

Deviation from parent: The parent used pure seasonal ratio for short-lag origins.
This version adds a 3-week linear trend adjustment to capture within-season
acceleration during the rising phase of flu season, reducing under-prediction
on short-lag origins during sharp rises.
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
        # Short-lag: seasonal ratio + trend adjustment

        # Step 1: Seasonal ratio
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
                prediction_ratio = ratio * last_year_target
            else:
                # Ratio out of reasonable range, fall back to persistence
                prediction_ratio = last_obs_value
        else:
            # Anchors too far off or zero denominator, fall back to persistence
            prediction_ratio = last_obs_value

        # Step 2: 3-week linear trend
        trend_anchor = last_obs_date - pd.Timedelta(days=21)
        date_diffs_trend = (df["date"] - trend_anchor).abs()
        min_diff_idx_trend = int(date_diffs_trend.idxmin())
        min_diff_days_trend = int(date_diffs_trend.iloc[min_diff_idx_trend].days)

        if min_diff_days_trend <= 14:
            obs_3wk_ago_value = float(df.loc[min_diff_idx_trend, "admissions"])
            trend = (last_obs_value - obs_3wk_ago_value) / 3.0
            trend_adjustment = 0.5 * trend
            # Cap to prevent over-correction when ratio is small
            cap = 0.3 * prediction_ratio
            trend_adjustment = max(-cap, min(cap, trend_adjustment))
            prediction = prediction_ratio + trend_adjustment
        else:
            # No reliable 3-week-ago observation, use ratio only
            prediction = prediction_ratio

    else:
        # Long-lag: seasonal blend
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
    prediction = max(0.0, float(prediction))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```