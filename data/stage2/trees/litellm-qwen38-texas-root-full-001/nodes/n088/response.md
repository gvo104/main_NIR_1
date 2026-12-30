

```python
"""
Regression-based trend-seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from 364 days (52 weeks) before
  target_end_date, with fallback to the closest row within ±7 days, then to the
  last observation.
- If target_lag_days <= 14 (short-lag origins): fit a linear regression (OLS,
  degree-1 polyfit) on the last min(6, n) observations with x = 0..k-1 as week
  indices. Extrapolate to the target date using weeks_to_target =
  target_lag_days/7.0, computing trend_estimate = intercept + slope*(k-1 +
  weeks_to_target). Clamp to nonnegative. Blend 50/50 with seasonal naive.
- If n < 3, fall back to the original 2-point slope computation.
- If n < 2, use last_obs as trend_estimate.
- If target_lag_days > 14 (long-lag origins): use seasonal naive alone.

Deviation from parent: The parent used an adaptive weight based on CV of
week-over-week changes. This implementation uses a fixed 50/50 blend as
specified by the planner direction, and replaces the 2-point slope with a
regression on up to 6 recent points for a more stable trend estimate.

Applicability: During volatile upturns where a single recent jump would
dominate a 2-point slope, the regression-based approach provides a more
stable trend estimate by averaging over multiple recent observations.
"""

import json
import math
import os

import numpy as np
import pandas as pd


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_obs_date = df.iloc[-1]["date"]
        last_obs = float(df.iloc[-1]["admissions"])
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal_naive: value from 364 days before target_end_date
        target_364 = target_end_date - pd.Timedelta(days=364)

        # Try exact match first
        exact_mask = df["date"] == target_364
        if exact_mask.any():
            seasonal_naive = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Fallback: closest row within ±7 days
            diffs = (df["date"] - target_364).abs()
            within_7 = diffs <= pd.Timedelta(days=7)
            if within_7.any():
                idx = diffs[within_7].idxmin()
                seasonal_naive = float(df.loc[idx, "admissions"])
            else:
                # Fallback: last observation
                seasonal_naive = float(df.iloc[-1]["admissions"])

        # Branch based on lag
        if target_lag_days <= 14:
            # Short-lag: regression-based trend-seasonal blend
            if n >= 3:
                # Fit OLS on last min(6, n) rows
                k = min(6, n)
                recent_values = df["admissions"].iloc[-k:].values.astype(float)
                x = np.arange(k, dtype=float)
                # polyfit degree 1: returns [slope, intercept]
                slope, intercept = np.polyfit(x, recent_values, 1)
                weeks_to_target = max(0.0, target_lag_days) / 7.0
                trend_estimate = intercept + slope * (k - 1 + weeks_to_target)
            elif n >= 2:
                # Fallback: original 2-point slope
                second_last_obs = float(df.iloc[-2]["admissions"])
                second_last_date = df.iloc[-2]["date"]
                weeks_between = (last_obs_date - second_last_date).days / 7.0
                if weeks_between == 0.0:
                    weeks_between = 1.0
                slope = (last_obs - second_last_obs) / weeks_between
                weeks_to_target = max(0.0, target_lag_days) / 7.0
                trend_estimate = last_obs + slope * weeks_to_target
            else:
                # Fallback: if n < 2, use last_obs as trend_estimate
                trend_estimate = last_obs

            # Clamp to nonnegative
            trend_estimate = max(0.0, trend_estimate)

            # Fixed 50/50 blend
            prediction = 0.5 * trend_estimate + 0.5 * seasonal_naive
        else:
            # Long-lag: seasonal naive only
            prediction = seasonal_naive

    # Safety: ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```