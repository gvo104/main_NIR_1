

```python
"""
Persistence short-lag with seasonal median long-lag for weekly Illinois influenza
hospital admissions forecasting.

Mechanism:
  1. Load history.csv, parse dates, sort. Load task.json for target_end_date.
  2. Compute gap_days = (target_end_date - last_observation_date).days.
  3. If gap_days <= 21 (short-lag):
     - prediction = last observation value (persistence).
  4. If gap_days > 21 (long-lag):
     - For each unique year in the series, find the observation closest to
       (year, target_month, target_day). Include only if within ±35 days.
     - prediction = median of collected values.
     - Fallback: if no values found, use last observation.
  5. Clip to max(0, prediction). If non-finite, set to 0.

Rationale: The persistence baseline (MAE 275.23) outperforms the parent's linear
trend extrapolation (MAE 289.85) by 14.6 points. The linear trend component is
net negative across the 28 short-lag origins that dominate the score. Reverting
to persistence for short-lag while retaining the seasonal median for long-lag
should reduce MAE below 275 by keeping the long-lag improvement.

Deviation from direction: None. The implementation follows the direction exactly.
"""

import json
import os
import numpy as np
import pandas as pd


def load_history(path):
    """Load history.csv and return a float Series indexed by date, sorted."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    series = df.set_index("date")["admissions"].astype(float)
    return series


def long_lag_forecast(series, target_end_date):
    """Multi-year seasonal median: median of observations at same calendar position."""
    target_month = target_end_date.month
    target_day = target_end_date.day

    values = []
    for year in sorted(set(series.index.year)):
        try:
            target_in_year = pd.Timestamp(year=year, month=target_month, day=target_day)
        except ValueError:
            # Handle edge cases like Feb 29 in non-leap years
            continue

        if len(series) == 0:
            continue

        idx = series.index.get_indexer([target_in_year], method="nearest")[0]
        if idx >= 0:
            obs_date = series.index[idx]
            if abs((obs_date - target_in_year).days) <= 35:
                values.append(float(series.iloc[idx]))

    if len(values) == 0:
        return float(series.iloc[-1])

    return float(np.median(values))


def main():
    # Load task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Load history
    series = load_history("./input/history.csv")

    if len(series) == 0:
        prediction = 0.0
    else:
        gap_days = (target_end_date - series.index[-1]).days

        if gap_days <= 21:
            # Persistence: use the last observation value
            prediction = float(series.iloc[-1])
        else:
            prediction = long_lag_forecast(series, target_end_date)

    # Ensure nonnegative and finite
    prediction = max(0.0, float(prediction))
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```