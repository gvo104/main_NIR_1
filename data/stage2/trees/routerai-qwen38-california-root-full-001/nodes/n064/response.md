```python
"""
Seasonal naive (single nearest prior-year) for long-lag weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use persistence - the last observed admissions value as the forecast.
- For long-lag origins (>28 days):
  1. Compute prior_year_target = target_end_date - 364 days.
  2. Find the nearest observation in history within 7 days of prior_year_target
     (earlier date wins ties).
  3. If found, prediction = that observation's admissions value.
  4. Fallback if not found: use the median of all admissions in history.
  5. Fallback if history is empty: prediction = 0.
- Clip to finite nonnegative.

Applicability: Best when the last observation is close to the target date
(persistence captures recent level) or when a single prior-year same-week
observation is available (seasonal naive avoids the aggregation bias of
multi-year medians that are sensitive to atypical peaks or troughs in any
single year).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple. Uses earlier date for ties (df is sorted ascending).
    """
    date_diffs = (df["date"] - target_date).abs()
    min_diff_pos = int(date_diffs.values.argmin())
    min_diff = date_diffs.iloc[min_diff_pos]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].iloc[min_diff_pos]), True
    return None, False


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        last_value = float(df["admissions"].iloc[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 28:
            # Short-lag: persistence
            prediction = last_value
        else:
            # Long-lag: seasonal naive (single nearest prior-year)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)
            if found and prior_val is not None:
                prediction = prior_val
            else:
                # Fallback: median of all admissions
                prediction = float(df["admissions"].median())

    # Ensure nonnegative and finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```