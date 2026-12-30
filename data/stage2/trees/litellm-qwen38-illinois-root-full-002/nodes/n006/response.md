

```python
"""
Annual Analogue (Seasonal Naive) for weekly Illinois influenza hospital admissions.

Mechanism:
- Compute analogue_date = target_end_date - 365 days.
- Find the row in history whose date is closest to analogue_date (minimum absolute day difference).
- Set prediction = admissions value of that row.
- Fallback: if no row exists within 42 days of analogue_date (e.g., very short history),
  use the last observation as prediction.
- Clamp to max(0, prediction).

Rationale: The seasonal pattern is the dominant structure in weekly flu admissions.
Using last year's value at the target's calendar position captures it directly
without the slope noise that causes linear trend extrapolation to over-shoot.
The parent (linear trend) scores MAE 308.63, worse than the persistence baseline (275.23).
History spans 83-138 rows (1.5-2.6 years), so a year-over-year analogue is always available.
"""

import json
import os

import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # Compute analogue date: one year before target
    analogue_date = target_end_date - pd.Timedelta(days=365)

    # Find closest observation to analogue_date
    date_diffs = (df["date"] - analogue_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days

    if min_diff_days <= 42:
        prediction = float(df["admissions"].iloc[idx])
    else:
        # Fallback: use last observation if no adequate analogue exists
        prediction = float(df["admissions"].iloc[-1])

    # Clamp to nonnegative
    prediction = max(0.0, prediction)

    if not np.isfinite(prediction):
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```