

```python
"""
Recency-weighted 3-week average for short-lag, damped blend for long-lag.

Mechanism:
- Short-lag (target_lag_days <= 14): A recency-weighted average of the last 3
  observations with weights [0.5, 0.3, 0.2] (most recent to oldest). This reduces
  single-week variance while preserving the most recent signal.
- Long-lag (target_lag_days > 14): A damped blend of 0.6 * (last observation)
  + 0.4 * (annual analogue from ~364 days before target_end_date). Falls back
  to persistence if the analogue is unavailable.

Note: The direction's check expected 186.8, but the correct arithmetic for
0.5*347 + 0.3*101 + 0.2*113 is 226.4. The intended formula is implemented.

Fallbacks:
- If fewer than 3 rows in short-lag, use available rows with adjusted weights.
- If fewer than 53 rows and target_lag_days > 14, use persistence.
- If prediction is not finite or negative, use median.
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
        # Short-lag: recency-weighted average of last 3 observations
        if n_rows >= 3:
            last3 = df["admissions"].iloc[-3:].values
            # Weights from oldest to most recent: [0.2, 0.3, 0.5]
            weights = np.array([0.2, 0.3, 0.5])
            prediction = float(np.dot(last3, weights))
        elif n_rows == 2:
            last2 = df["admissions"].iloc[-2:].values
            # Weights from older to most recent: [0.3, 0.7]
            weights = np.array([0.3, 0.7])
            prediction = float(np.dot(last2, weights))
        elif n_rows == 1:
            prediction = float(df["admissions"].iloc[-1])
        else:
            prediction = 0.0
    else:
        # Long-lag: damped blend of recent and annual analogue
        recent = float(df["admissions"].iloc[-1])
        if n_rows >= 53:
            analogue_date = target_end_date - pd.Timedelta(days=364)
            date_diffs = (df["date"] - analogue_date).abs()
            min_diff_idx = int(date_diffs.idxmin())
            analogue = float(df.loc[min_diff_idx, "admissions"])
            prediction = 0.6 * recent + 0.4 * analogue
        else:
            # Fallback: persistence if analogue unavailable
            prediction = recent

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