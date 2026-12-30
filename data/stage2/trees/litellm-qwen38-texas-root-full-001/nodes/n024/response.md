

```python
"""
Multi-year seasonal median anchor for Texas influenza hospital admissions.

Mechanism:
- If the gap between the last published observation and the target week is <= 21 days,
  use simple persistence (last observation value).
- If the gap is > 21 days, pool observations from multiple prior years at the same
  calendar period and use their median as the forecast.
  Specifically, for offset in [1, 2, 3], find all rows within 14 days of
  (target_end_date - offset years), pool all values, and take the median.
- Fallback: if pool is empty, use last valid observation. If no valid observation, use 0.

Rationale:
The parent's single prior-year anchor (nearest point to target-1yr) underperforms
pure persistence by ~78 points on average across the 7 long-lag origins, indicating
the single-year value is noisy. With 83+ rows spanning ~1.6 years, at least two prior
years of the same calendar period are available, providing a more stable seasonal
estimate via the multi-year median.

No material deviation from the selected planner direction.
"""

import json
import os
import numpy as np
import pandas as pd


def _multi_year_median(df, target_end_date, fallback_val=None):
    """Pool observations from multiple prior years at the same calendar period
    and return their median. Falls back to fallback_val or 0 if pool is empty."""
    pool = []

    for offset in [1, 2, 3]:
        anchor_date = target_end_date - pd.DateOffset(years=offset)
        diffs = (df["date"] - anchor_date).abs()
        mask = diffs <= pd.Timedelta(days=14)
        candidates = df[mask]

        for _, row in candidates.iterrows():
            if pd.notna(row["admissions"]):
                pool.append(float(row["admissions"]))

    if len(pool) > 0:
        return max(0.0, float(np.median(pool)))

    # Fallback: last valid observation
    if fallback_val is not None and np.isfinite(fallback_val):
        return max(0.0, float(fallback_val))

    return 0.0


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Safety: keep only observations published on or before issue_date
    df = df[df["date"] <= issue_date].reset_index(drop=True)

    # Find d0/v0: latest non-missing row
    d0 = None
    v0 = None
    for i in range(len(df) - 1, -1, -1):
        val = df["admissions"].iloc[i]
        if pd.notna(val):
            d0 = df["date"].iloc[i]
            v0 = float(val)
            break

    if d0 is None:
        # No valid observation, go directly to multi-year median
        prediction = _multi_year_median(df, target_end_date)
    else:
        lag = (target_end_date - d0).days
        if lag <= 21:
            prediction = max(0.0, v0)
        else:
            prediction = _multi_year_median(df, target_end_date, v0)

    # Ensure finite nonnegative
    if prediction is None or not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(prediction)}, f)


if __name__ == "__main__":
    main()
```