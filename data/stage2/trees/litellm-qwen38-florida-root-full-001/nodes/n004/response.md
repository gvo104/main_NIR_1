

```python
"""
Lag-adaptive persistence/analogue switch for weekly Florida influenza hospital admissions.

Mechanism:
- Short-lag (target_lag_days <= 14): The most recent observation is used as the
  forecast (persistence). Flu admissions have strong week-to-week autocorrelation,
  so a 1-2 week old observation is a better predictor than a 52-week old analogue.
- Long-lag (target_lag_days > 14): The annual analogue (target_end_date - 364 days)
  is used. When recent data is 4-5 months stale and in a different seasonal position,
  the same calendar period from last year is the dominant signal.

Fallbacks:
- If history has fewer than 53 rows and target_lag_days > 14, use the median.
- If prediction is not finite or negative, use the median.

No material deviation from the assigned direction.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task.json for target_end_date
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history.csv
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n_rows = len(df)

    # Compute target_lag_days: gap between last observation and target
    target_lag_days = (target_end_date - df["date"].iloc[-1]).days

    if target_lag_days <= 14:
        # Short-lag: use most recent observation (persistence)
        prediction = float(df["admissions"].iloc[-1])
    else:
        # Long-lag: use annual analogue
        if n_rows < 53:
            # Fallback: insufficient history for reliable analogue
            prediction = float(df["admissions"].median())
        else:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            prediction = float(df.loc[min_diff_idx, "admissions"])

    # Safety: ensure prediction is finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = float(df["admissions"].median())

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```