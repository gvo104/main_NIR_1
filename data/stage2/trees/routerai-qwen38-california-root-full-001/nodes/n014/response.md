```python
"""
Persistence short-lag, seasonal naive long-lag for weekly CA influenza hospital admissions.

Mechanism:
- For short-lag origins (last observation within 28 days of target_end_date):
  Use persistence - the last observed admissions value as the forecast.
  This removes the noise from the parent's ratio scaling mechanism, which
  was too noisy for weekly flu admissions with high week-to-week variance.
- For long-lag origins (>28 days): use the nearest prior-year same-week
  observation (within 7 days); if unavailable, use the overall median.
- Fallback: if history is empty, prediction = 0.

Applicability: Best when the last observation is close to the target date
(persistence captures recent level) or when a clear seasonal pattern exists
(prior-year same-week captures annual recurrence).

Deviation from instructions: None. Implements the direction exactly as specified.
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_obs(df, target_date, max_days=7):
    """Find the observation in df closest to target_date within max_days.
    Returns (value, found) tuple."""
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
            # Long-lag: seasonal naive (prior year same week)
            prior_year_target = target_end_date - pd.Timedelta(days=364)
            prior_val, found = find_nearest_obs(df, prior_year_target, max_days=7)

            if found and prior_val is not None:
                prediction = prior_val
            else:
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