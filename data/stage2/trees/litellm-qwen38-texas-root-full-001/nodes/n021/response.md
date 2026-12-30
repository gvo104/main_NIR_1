

```python
"""
Multi-week seasonal smoothing for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal reference date: target_end_date - 364 days (one 52-week year).
- Find ALL history rows within ±7 days of the seasonal reference date.
- seasonal_estimate = mean of all matching rows (reduces variance vs single point).
- If no rows within ±7 days, fallback to last observation.
- Compute recent_level: median of last min(4, n) values.
- If lag <= 14 days: forecast = 0.5 * recent_level + 0.5 * seasonal_estimate.
- If lag > 14 days: forecast = seasonal_estimate.

Deviation from parent: Instead of selecting the single closest row to the 364-day
reference, we average all rows within ±7 days. This reduces estimation noise
especially for long-lag origins where the seasonal signal is the sole forecast.

Control check: target_end_date=2024-11-16, last_obs=2024-04-27, lag=203>14,
seasonal_reference=2023-11-18, seasonal_estimate = mean of all rows within
±7 days of 2023-11-18 (includes 373 on 2023-11-18), forecast = seasonal_estimate.
"""

import json
import math
import os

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
        target_lag_days = (target_end_date - last_obs_date).days

        # Compute seasonal reference date: 364 days before target_end_date
        seasonal_ref = target_end_date - pd.Timedelta(days=364)

        # Find all rows within ±7 days of seasonal reference
        diffs = (df["date"] - seasonal_ref).abs()
        within_7 = diffs <= pd.Timedelta(days=7)

        if within_7.any():
            seasonal_estimate = float(df.loc[within_7, "admissions"].mean())
        else:
            # Fallback: last observation
            seasonal_estimate = float(df.iloc[-1]["admissions"])

        # Compute recent_level: median of last min(4, n) values
        k = min(4, n)
        recent_level = float(df["admissions"].iloc[-k:].median())

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * recent_level + 0.5 * seasonal_estimate
        else:
            prediction = seasonal_estimate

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