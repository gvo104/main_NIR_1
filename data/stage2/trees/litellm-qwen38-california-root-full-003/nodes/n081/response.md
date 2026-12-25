

```python
"""
Long-lag 52-week calendar seasonal analog for weekly California influenza hospital admissions.

Mechanism:
- Compute target_lag_days = (target_end_date - last_observed_date).days
- If target_lag_days <= 28: forecast = mean of the last min(4, n) observations (short-lag rule).
- If target_lag_days > 28:
  - Compute analog_date = target_end_date - 364 days (one calendar year earlier).
  - Find the history observation with the minimum absolute day difference to analog_date.
  - If that gap <= 14 days, prediction = admissions at that date (direct 52-week seasonal analog).
  - Otherwise, use the mean of rows whose date month equals target_end_date.month and
    year equals target_end_date.year - 1.
  - If that mask count is 0, use the overall mean of all observations.
- Clip to nonnegative and ensure finite.

Rationale: For long-lag origins (target_lag_days > 28), recent spring admissions are stale
and the relevant signal is the same calendar week from the previous flu season. Using a
direct 52-week seasonal analog should reduce error on the 7 long-lag origins by directly
using last year's same-week level rather than a smooth harmonic average.

Applicability: Designed for the observed validation regime where 28 origins have ~14-day lag
and 7 origins have 161-203 day lag. The 52-week analog directly targets the seasonal
pattern without parametric smoothing.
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

    n = len(df)

    if n == 0:
        prediction = 0.0
    else:
        dates = pd.DatetimeIndex(df["date"].values)
        y = df["admissions"].values.astype(float)

        last_date = dates[-1]
        target_lag_days = (target_end_date - last_date).days

        if target_lag_days <= 28:
            # Short lag: mean of last min(4, n) observations
            k = min(4, n)
            prediction = float(np.mean(y[-k:]))
        else:
            # Long lag: 52-week seasonal analog
            analog_date = target_end_date - pd.Timedelta(days=364)

            # Find the history date closest to analog_date
            date_diffs = np.abs((dates - analog_date).days).values
            idx = int(np.argmin(date_diffs))

            if date_diffs[idx] <= 14:
                # Direct seasonal analog: use the observation at the nearest date
                prediction = float(y[idx])
            else:
                # Fallback: mean of same month, previous year
                target_month = target_end_date.month
                target_year = target_end_date.year
                mask = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == target_year - 1
                )
                if mask.any():
                    prediction = float(y[mask.values].mean())
                else:
                    prediction = float(np.mean(y))

    # Clip to nonnegative
    prediction = max(0.0, float(prediction))

    # Safety: ensure finite
    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```