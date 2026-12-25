

```python
#!/usr/bin/env python3
"""
Median 3-point seasonal analogue for weekly NY influenza hospital admissions forecasting.

Mechanism:
- Compute gap_days = (target_end_date - last_date).days
- Compute analogue_date = target_end_date - 364d
- Find the 3 observations in the history with dates closest to analogue_date (by absolute day difference).
  If fewer than 3 rows exist, use all available. seasonal_analogue = median of their admissions.
- Branch on gap_days:
  - If gap_days <= 21: forecast = 0.6 * last_obs + 0.4 * seasonal_analogue (or last_obs if None)
  - If 22 <= gap_days <= 60: forecast = 0.5 * mean(last 3) + 0.5 * seasonal_analogue (or mean(last 3) if None)
  - If gap_days > 60: forecast = 0.9 * seasonal_analogue + 0.1 * mean(last 3) (or mean(last 3) if None)
- Clip to nonnegative, NaN to 0.
- Fallback: if history is empty, write 0.0.

Rationale: The parent uses a single closest prior-year point as the seasonal analogue.
In the long-lag case (>60 days), that single point carries 90% of the forecast weight.
If that point is an outlier relative to its neighbors, the forecast is inflated or deflated.
Using the median of the 3 nearest observations provides a more robust seasonal estimate,
reducing sensitivity to a single anomalous week in the prior-year data.

Deviation from parent: Replaced the single-point find_closest (with 21-day window) with
a 3-nearest median (no distance window). This is strictly more robust and always finds
a value if the history has any rows.
"""

import json
import os
import pandas as pd
import numpy as np


def find_3_closest_median(df, target_date):
    """Find the 3 observations in df with dates closest to target_date, return median of their admissions."""
    if len(df) == 0:
        return None
    diffs = (df["date"] - target_date).abs()
    n = min(3, len(df))
    idx = diffs.nsmallest(n).index
    return float(df.loc[idx, "admissions"].median())


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Compute seasonal analogue: median of 3 nearest observations to (target_end_date - 364d)
    analogue_date = target_end_date - pd.Timedelta(days=364)
    seasonal_analogue = find_3_closest_median(df, analogue_date)

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        if seasonal_analogue is None:
            forecast = last_obs
        else:
            forecast = 0.6 * last_obs + 0.4 * seasonal_analogue
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue
        else:
            forecast = recent_mean
    else:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue is not None:
            forecast = 0.9 * seasonal_analogue + 0.1 * recent_mean
        else:
            forecast = recent_mean

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```