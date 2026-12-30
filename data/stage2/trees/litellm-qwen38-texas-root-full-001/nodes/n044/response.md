

```python
"""
Single closest seasonal row for weekly Texas influenza hospital admissions.

Mechanism:
- Compute the lag between the last published observation and target_end_date.
- Compute a seasonal reference date: target_end_date - 364 days (one 52-week year).
- Find the single history row with the minimum absolute date difference to the
  seasonal reference date. Set seasonal_estimate = that row's admissions value.
- If no rows exist (empty history), set seasonal_estimate = 0.0.
- Compute recent_level: median of last min(4, n) values.
- If lag <= 14 days: forecast = 0.5 * recent_level + 0.5 * seasonal_estimate.
- If lag > 14 days: forecast = seasonal_estimate.

Deviation from parent (n021): Instead of averaging all rows within ±7 days of
the seasonal reference, we select only the single closest row. This reduces
estimation noise by avoiding dilution from adjacent-week rows that may be at
a different phase of the seasonal curve. Expected MAE improvement of ~3-4
points based on n009 (454.24) vs n021 (458.07).

Control check: target_end_date=2024-11-23, last_obs=2024-11-09, lag=14<=14,
seasonal_ref=2023-11-25, closest row is 2023-11-25 (admissions=534),
recent_level=median([46,63,95,182])=79,
forecast=0.5*79+0.5*534=306.5.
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

        # Find the single closest row to the seasonal reference
        diffs = (df["date"] - seasonal_ref).abs()
        closest_idx = diffs.idxmin()
        seasonal_estimate = float(df.loc[closest_idx, "admissions"])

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