

```python
"""
Annual Analogue forecast for weekly Florida influenza hospital admissions.

Mechanism: The primary signal is the admissions value at the same calendar
period one year prior (target_end_date - 364 days, preserving day-of-week).
This captures the strong annual seasonality of flu admissions (Dec-Jan peaks,
Jul-Aug troughs).

Applicability: Works in both short-lag and long-lag regimes. In long-lag
where recent data is stale, the seasonal position from last year is the
dominant signal.

Fallbacks:
- If history has fewer than 53 rows, use the median of all observations.
- If no row is within 14 days of the analogue date, use the row with
  minimum absolute date difference (same operation, explicitly stated).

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

    if n_rows < 53:
        # Fallback: insufficient history, use median
        prediction = float(df["admissions"].median())
    else:
        # Compute analogue date: target_end_date - 364 days (52 weeks)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row in history with date closest to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        min_diff_idx = int(date_diffs.idxmin())
        min_diff = date_diffs.loc[min_diff_idx]

        # Whether within 14 days or not, use the closest row
        # (step 4 and step 5 of the direction both resolve to the nearest row)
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