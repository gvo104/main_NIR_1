

```python
"""
Ratio-scaled annual analogue for NY influenza hospital admissions.

Mechanism:
1. Find the annual analogue A: the observation closest to (target_end_date - 364 days).
2. Compute a ratio R = mean(last 4 recent values) / mean(corresponding last-year values),
   where corresponding last-year values are observations within +/-3 days of
   (recent_date - 364 days).
3. If at least 2 corresponding values are found and their mean > 0, forecast = R * A.
   Otherwise, forecast = A (unadjusted analogue).
4. If no observation is within 28 days of the analogue date, use the median of all
   admissions as A instead.
5. Clip to nonnegative.

This adjusts the seasonal analogue for year-over-year intensity changes,
improving over the unadjusted analogue when the current season deviates
from last year's level. No learned parameters; fully deterministic.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # If history is empty, forecast = 0
    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Step 2: Compute annual analogue
    target_analogue_date = target_end_date - pd.Timedelta(days=364)
    date_diffs = (history["date"] - target_analogue_date).abs()
    idx_A = date_diffs.idxmin()
    A = float(history["admissions"].iloc[idx_A])

    # Step 5 fallback: if no observation within 28 days of analogue date, use median
    if date_diffs.min() > pd.Timedelta(days=28):
        A = float(history["admissions"].median())

    # Step 3: Compute ratio R
    n_recent = min(4, len(history))
    recent = history.iloc[-n_recent:]
    recent_vals = recent["admissions"].values.astype(float)

    corresponding_vals = []
    for i in range(n_recent):
        row_date = history["date"].iloc[len(history) - n_recent + i]
        target_date = row_date - pd.Timedelta(days=364)
        diffs = (history["date"] - target_date).abs()
        min_diff = diffs.min()
        if min_diff <= pd.Timedelta(days=3):
            idx_match = diffs.idxmin()
            corresponding_vals.append(float(history["admissions"].iloc[idx_match]))

    # Step 4: Apply ratio if conditions met
    if len(corresponding_vals) >= 2 and np.mean(corresponding_vals) > 0:
        R = np.mean(recent_vals) / np.mean(corresponding_vals)
        forecast = R * A
    else:
        forecast = A

    # Step 6: Clip to nonnegative
    forecast = max(0.0, float(forecast))

    # Step 7: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```