

```python
"""
Exponentially weighted recent average (uniform across lags).

Mechanism:
  1. Read task.json and history.csv. Sort by date.
  2. Take the last N = min(12, len(df)) observations.
  3. Assign exponential weights: w_i = 0.5 ** (i / half_life) where i is the
     number of weeks from the most recent observation (i=0 for most recent,
     i=1 for one week prior, etc.) and half_life = 4.0.
  4. forecast = sum(w_i * y_i) / sum(w_i).
  5. Clip to max(0, forecast).
  6. Fallback: if len(df) == 0, forecast = 0. If len(df) == 1, forecast =
     that single value.
  7. Ensure finite and nonnegative. Write to ./working/prediction.json.

Applicability:
  Provides a robust level estimate that naturally adapts to the data
  availability. For short-lag origins the most recent points dominate; for
  long-lag origins it still reflects the last observed level rather than an
  uncertain seasonal analogue. No lag-based switching needed.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) == 0:
        forecast = 0.0
    elif len(df) == 1:
        forecast = float(df["admissions"].iloc[0])
    else:
        # Take the last N observations
        n = min(12, len(df))
        recent = df.tail(n).reset_index(drop=True)

        # Assign exponential weights: i=0 is most recent (last row)
        # i increases going backwards in time
        i = np.arange(n - 1, -1, -1)  # i = n-1, n-2, ..., 1, 0
        half_life = 4.0
        weights = 0.5 ** (i / half_life)

        values = recent["admissions"].values.astype(float)

        # Weighted average
        forecast = float(np.sum(weights * values) / np.sum(weights))

    # Ensure finite and nonnegative
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write prediction
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```