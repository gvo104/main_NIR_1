

```python
"""
Lag-adaptive seasonal blend for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal naive forecast: the value from the same week last year
  (364 days = 52 weeks before target_end_date), with fallbacks to the closest
  row within ±7 days, then to the last observation.
- Compute a recent level: median of the last up to 4 observations.
- If lag <= 14 days (short-lag origins where recent data is from the same season),
  blend 50/50 between recent level and seasonal naive.
- If lag > 14 days (long-lag origins where recent data is from a different season),
  use seasonal naive alone.

Applicability: For short-lag origins, the recent level carries information about
the current season's trajectory that a pure seasonal lookup misses. For long-lag
origins, the recent level is from a different season and uninformative, so the
forecast relies entirely on the seasonal naive. Blending by lag exploits both
signals where they are valid.

Control check: target_end_date=2024-11-16, last_obs=2024-04-27, lag=203>14,
seasonal_naive from 2023-11-18=373, forecast=373.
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

        # Compute recent_level: median of last min(4, n) values
        k = min(4, n)
        recent_level = float(df["admissions"].iloc[-k:].median())

        # Blend based on lag
        if target_lag_days <= 14:
            prediction = 0.5 * recent_level + 0.5 * seasonal_naive
        else:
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