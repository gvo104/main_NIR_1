

```python
"""
Multi-year seasonal average for long-lag forecasting of weekly California
influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = last observed admissions (persistence).
- If target_lag_days > 28: for k = 1, 2, 3, ..., compute anchor_date =
  target_end_date - 364*k days. Find all history rows whose date is within
  ±14 days of anchor_date. Collect all such admissions values across all k.
  Prediction = mean of all collected values.
  If no values found, fall back to overall mean of all history admissions.
- Forecast is clipped to nonnegative and checked for finiteness.

Deviation from parent: Instead of using only the single closest row to
target_end_date - 364 days (k=1), this implementation averages across
multiple years' observations near the target date. This reduces variance
from single-year anomalies, particularly useful for the 7 long-lag origins
where the last observation is 4-5 months stale. The hypothesis is that
averaging e.g. November 2022 and November 2023 values gives a more central
seasonal estimate than relying solely on the 2023 value, which may reflect
an atypically severe season.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = pd.DatetimeIndex(df["date"].values)
    y = df["admissions"].values.astype(float)
    n = len(df)

    last_observed_date = dates[-1]
    target_lag_days = (target_end_date - last_observed_date).days

    if target_lag_days <= 28:
        # Short lag: persistence (last observed value)
        prediction = float(y[-1])
    else:
        # Long lag: multi-year seasonal average
        collected_values = []
        first_date = dates[0]

        for k in range(1, 10):  # Up to 9 years back (safety bound)
            anchor_date = target_end_date - pd.Timedelta(days=364 * k)

            # Stop if even the latest possible matching date is before
            # the first observation — no further k will yield matches
            if anchor_date + pd.Timedelta(days=14) < first_date:
                break

            # Find all rows within ±14 days of anchor_date
            date_diffs = np.abs((dates - anchor_date).days).values
            mask = date_diffs <= 14
            if mask.any():
                collected_values.extend(y[mask].tolist())

        if collected_values:
            prediction = float(np.mean(collected_values))
        else:
            prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, prediction)

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = float(np.mean(y))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```