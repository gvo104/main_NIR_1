

```python
"""
Shrunk additive offset for long lags - weekly Florida influenza hospital admissions.

Mechanism:
  1. Read and sort history.csv by date.
  2. Read target_end_date from task.json.
  3. Compute lag_days = (target_end_date - last_date).days.
  4. If lag_days <= 28: prediction = last_val (latest observation).
  5. Otherwise (long lag):
     a. Find seasonal anchor T: closest row to (target_end_date - 364d) within 35 days,
        breaking ties by earliest date. If none found, T = last_val.
     b. Find offset counterpart: closest row to (last_date - 364d) within 35 days,
        breaking ties by earliest date. If found, D = last_val - counterpart_val; else D = 0.
     c. Shrink D: D = 0.5 * D, capped to +/- 0.75 * max(T, last_val, 1.0).
     d. prediction = T + D.
  6. If prediction is not finite or negative, set to 0.

This avoids over-scaling by using an additive (shrunk) offset rather than a
multiplicative ratio. The seasonal anchor T captures the previous-year level at
the target time, and the halved offset D captures the current-season deviation
from the previous year more conservatively.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - last_date = 2024-04-27, last_val = 266
  - lag_days = 203 > 28 -> long lag branch
  - seasonal_date = 2024-11-16 - 364d = 2023-11-18 -> T = 652
  - offset_date = 2024-04-27 - 364d = 2023-04-29 -> counterpart = 137
  - D = 266 - 137 = 129, halved = 64.5, cap = 0.75*652 = 489 -> D = 64.5
  - prediction = 652 + 64.5 = 716.5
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
        prediction = last_val
    else:
        # Step 6: Find seasonal anchor T
        seasonal_date = target_end_date - pd.Timedelta(days=364)
        seasonal_result = find_closest_row(df, seasonal_date, max_days=35)
        if seasonal_result is not None:
            T = seasonal_result[1]
        else:
            T = last_val

        # Step 7: Find offset counterpart
        offset_date = last_date - pd.Timedelta(days=364)
        offset_result = find_closest_row(df, offset_date, max_days=35)
        if offset_result is not None:
            D = last_val - offset_result[1]
        else:
            D = 0.0

        # Step 8: Shrink and cap D
        D = 0.5 * D
        cap = 0.75 * max(T, last_val, 1.0)
        D = max(-cap, min(cap, D))

        # Step 9: prediction
        prediction = T + D

    # Step 10: Ensure finite and nonnegative
    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Step 11: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```