

```python
"""
Two-week smoothed persistence for short lags; damped seasonal blend for long lags.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28 (short-lag branch):
     - If at least 2 rows available: prediction = (last_val + second_last_val) / 2.0
     - Otherwise: prediction = last_val
  5. If lag_days > 28 (long-lag branch):
     a. Find seasonal anchor T: closest row to (target_end_date - 364d) within 35 days,
        breaking ties by earliest date. If none found, T = last_val.
     b. prediction = 0.7 * T + 0.3 * last_val.
  6. Clamp to nonnegative finite.

Rationale: In the short-lag case (lag <= 28 days), the target is very close to the
last observation. Week-to-week variability in flu admissions can be large (e.g., a
3.4x jump between consecutive weeks), so averaging the last two observations
reduces single-week noise and yields a more stable forecast than pure persistence.

Control trace (issue_date=2024-11-13, target_end_date=2024-11-23):
  - last_date = 2024-11-09, last_val = 347
  - second_last_date = 2024-11-02, second_last_val = 101
  - lag_days = (2024-11-23 - 2024-11-09).days = 14 <= 28 -> short-lag branch
  - prediction = (347 + 101) / 2.0 = 224.0
"""

import json
import os
import pandas as pd
import numpy as np


def find_closest_row(df, target_date, max_days=35):
    """Find the row in df closest to target_date within max_days.
    Ties broken by earliest date (idxmin returns first minimum in sorted frame).
    Returns (date, admissions) or None if no row within max_days."""
    if len(df) == 0:
        return None
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_gap = date_diffs.min()
    if min_gap <= pd.Timedelta(days=max_days):
        return df.loc[idx, "date"], float(df.loc[idx, "admissions"])
    return None


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: average last two observations to reduce noise
        if len(df) >= 2:
            second_last_val = float(df.iloc[-2]["admissions"])
            prediction = (last_val + second_last_val) / 2.0
        else:
            prediction = last_val
    else:
        # Long-lag branch: seasonal blend
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_result = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_result is not None:
            T = seasonal_result[1]
        else:
            T = last_val

        prediction = 0.7 * T + 0.3 * last_val

    # Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```