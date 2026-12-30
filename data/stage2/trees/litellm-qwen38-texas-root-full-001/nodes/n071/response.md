

```python
#!/usr/bin/env python3
"""
Year-to-Year Seasonal Ratio Scaling for weekly Texas influenza hospital admissions.

Mechanism: Uses the 52-week seasonal analogue (b) scaled by the current/prior-year
ratio computed from the latest observation. Specifically:
- b = admissions value nearest to (target_end_date - 364 days) within 14 days
- a = admissions value nearest to (d_last - 364 days) within 14 days, where d_last
  is the most recent observation date
- ratio = x_last / a, bounded to [0.25, 4.0]
- prediction = max(0, b * ratio)

Fallbacks:
- If a is missing or zero: predict b (if available)
- If b is missing: predict mean of last 4 observations (or fewer)
- If history is empty: predict 0

Applicability: Best when the history contains both a prior-year target analogue
and a prior-year value near the latest observation. This imports the current
season's intensity relative to the prior year, improving forecasts when seasons
differ in level.

Material deviation: Replaced the parent's boolean-indexing approach in
find_nearest_value with a positional numpy argmin lookup. The parent failed on
all 35 origins with an IndexingError because `date_diff[mask]` produces a Series
with a filtered index that cannot be used as a boolean indexer on the original
DataFrame. The argmin approach is index-agnostic and eliminates this class of
error entirely while producing identical predictions.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def find_nearest_value(df, target_date, tolerance_days=14):
    """Find the admissions value at the row closest to target_date within tolerance.

    Uses positional numpy argmin on absolute date differences to avoid any
    index-alignment issues. If tied, argmin returns the first (earliest) occurrence.
    Returns the float value if found within tolerance, None otherwise.
    """
    dates = df["date"].values  # numpy datetime64[ns] array
    target = np.datetime64(target_date)
    diffs = np.abs((dates - target).astype("timedelta64[D]").astype(np.int64))
    idx = int(np.argmin(diffs))
    if diffs[idx] > tolerance_days:
        return None
    return float(df.iloc[idx]["admissions"])


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Defensive filter: only use rows on or before issue_date
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        d_last = df.iloc[-1]["date"]
        x_last = float(df.iloc[-1]["admissions"])

        # Compute b: nearest to target_end_date - 364 days
        d0 = target_end_date - timedelta(days=364)
        b = find_nearest_value(df, d0, tolerance_days=14)

        # Compute a: nearest to d_last - 364 days
        d_a = d_last - timedelta(days=364)
        a = find_nearest_value(df, d_a, tolerance_days=14)

        if a is not None and a > 0 and b is not None:
            ratio = x_last / a
            ratio = max(0.25, min(4.0, ratio))
            prediction = max(0.0, b * ratio)
        elif b is not None:
            prediction = b
        else:
            # Fallback: mean of last 4 observations
            last_n = min(4, len(df))
            prediction = float(df["admissions"].tail(last_n).mean())

    # Ensure prediction is finite and nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```