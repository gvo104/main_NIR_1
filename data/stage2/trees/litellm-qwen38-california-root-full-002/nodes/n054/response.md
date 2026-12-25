

```python
"""
Short-lag 3-week mean with long-lag seasonal-persistence blend.

Mechanism:
- When gap <= 60 days: use the arithmetic mean of the last 3 weeks' admissions
  as the forecast. This reduces variance compared to single-week persistence,
  particularly when the last value is at an extreme of the recent range.
- When gap > 60 days: compute seasonal_median via multi-year same-week logic
  (collect admissions from all prior-year rows within 7 days of
  target_end_date minus 364*k days for k=1,2,...; take median), then
  forecast = 0.5 * seasonal_median + 0.5 * last_admissions.

Fallbacks:
- If gap <= 60 and fewer than 3 rows exist, use the mean of all available rows.
- If history is empty, output 0.
- If seasonal_median cannot be computed (no candidates found), use last_admissions alone.
- If last_admissions is missing or nonfinite, use seasonal_median alone.
- If both are unavailable, use overall history median.

All date alignment is via calendar dates from task.json. No future observations used.
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def compute_seasonal_median(history, target_end_date):
    """Multi-year same-week seasonal median for stale targets.

    Collects admissions from all available prior-year rows within 7 days of
    target_end_date minus 364*k days for k=1,2,... and returns the median.
    Returns None if no candidates are found.
    """
    first_history_date = history["date"].iloc[0].to_pydatetime()
    candidates = []

    k = 1
    while True:
        anchor = target_end_date - timedelta(days=364 * k)
        if anchor < first_history_date:
            break
        anchor_ts = pd.Timestamp(anchor)
        mask = (history["date"] - anchor_ts).abs().dt.days <= 7
        rows = history.loc[mask, "admissions"]
        candidates.extend(rows.tolist())
        k += 1

    if len(candidates) > 0:
        return float(np.median(candidates))
    return None


def main():
    # Read task configuration
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")
    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")

    # Read history
    history = pd.read_csv("./input/history.csv")
    history["date"] = pd.to_datetime(history["date"])
    history = history.sort_values("date").reset_index(drop=True)

    # Keep rows on or before issue_date
    history = history[history["date"] <= pd.Timestamp(issue_date)].reset_index(
        drop=True
    )

    if len(history) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0}, f)
        return

    latest_history_date = history["date"].iloc[-1].to_pydatetime()
    gap = (target_end_date - latest_history_date).days

    # Get last admissions value
    last_admissions = history["admissions"].iloc[-1]
    last_valid = (
        pd.notna(last_admissions)
        and np.isfinite(last_admissions)
        and last_admissions >= 0
    )

    if gap <= 60:
        # Short-lag branch: mean of last 3 weeks
        n = len(history)
        if n >= 3:
            recent = history["admissions"].iloc[-3:].values
            recent = recent[np.isfinite(recent) & (recent >= 0)]
            if len(recent) > 0:
                forecast = float(np.mean(recent))
            else:
                forecast = 0.0
        else:
            # Fewer than 3 rows: use mean of all available
            vals = history["admissions"].values
            vals = vals[np.isfinite(vals) & (vals >= 0)]
            if len(vals) > 0:
                forecast = float(np.mean(vals))
            else:
                forecast = 0.0
    else:
        # Long-lag branch: equal-weight seasonal-persistence blend
        seasonal_median = compute_seasonal_median(history, target_end_date)

        if seasonal_median is not None and last_valid:
            forecast = 0.5 * seasonal_median + 0.5 * float(last_admissions)
        elif seasonal_median is not None:
            # last_admissions missing or nonfinite
            forecast = seasonal_median
        elif last_valid:
            # seasonal_median cannot be computed
            forecast = float(last_admissions)
        else:
            # Both unavailable: overall history median
            median_val = history["admissions"].median()
            if pd.notna(median_val) and np.isfinite(median_val):
                forecast = float(median_val)
            else:
                forecast = 0.0

    # Ensure nonnegative and finite
    forecast = max(0.0, forecast)
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```