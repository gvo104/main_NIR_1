

```python
"""
Bounded cross-season ratio long-lag forecast for weekly NY influenza admissions.

Mechanism:
- Parse task.json and history.csv, sort by date, keep rows with date <= issue_date.
- Compute h = max(1, round((target_end_date - last_date).days / 7)).
- Define nearest(date) as the value of the closest history row within 28 days, else None.
- If h <= 4 (short-lag):
  - Scan rows from the end backwards; for the first row where nearest(row.date - 364d)
    is not None and > 0, set ratio = row_value / prior_value.
  - target_prior = nearest(target_end_date - 364d).
  - If both ratio and target_prior exist: forecast = ratio * target_prior.
  - Otherwise: forecast = last_value.
- If h > 4 (long-lag):
  - target_prior = nearest(target_end_date - 364d)
  - last_prior = nearest(last_date - 364d)
  - If target_prior, last_prior, and last_prior > 0 all exist:
    ratio = min(max(last_value / last_prior, 0.5), 2.0)
    forecast = target_prior * ratio
  - Else if target_prior exists: forecast = target_prior
  - Else: forecast = median(admissions), or 0.0 if empty.
- Clip to 0.0 and write prediction.json.

Rationale: For long-lag origins (h > 4), the last released observation may be from a
different season (e.g., spring when target is fall). The prior-year target value alone
doesn't capture year-to-year intensity shifts. By scaling the prior-year target with a
bounded ratio (last_obs / last_obs_prior_year, clipped to [0.5, 2.0]), we capture a
real level shift while limiting extrapolation when the same-season signal is unreliable.

Deviation from plan: None.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_days=28):
    """Find the value of the closest history row to target_date within max_days.

    Returns the value (float) or None if no observation within max_days.
    """
    if len(dates) == 0:
        return None
    diffs = (dates - target_date).abs()
    idx = diffs.idxmin()
    if diffs.iloc[idx].days <= max_days:
        return float(values.iloc[idx])
    return None


def main():
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    # Keep only rows with date <= issue_date
    history = history[history["date"] <= issue_date].reset_index(drop=True)

    if len(history) == 0:
        forecast = 0.0
    else:
        last_date = history["date"].iloc[-1]
        last_value = float(history["admissions"].iloc[-1])
        dates = history["date"]
        values = history["admissions"]

        h = max(1, round((target_end_date - last_date).days / 7))

        if h <= 4:
            # Short-lag: find first valid ratio scanning from end backwards
            ratio = None
            for i in range(len(history) - 1, -1, -1):
                row_date = history["date"].iloc[i]
                row_value = float(history["admissions"].iloc[i])
                prior_date = row_date - pd.Timedelta(days=364)
                prior_val = nearest_value(dates, values, prior_date, max_days=28)
                if prior_val is not None and prior_val > 0:
                    ratio = row_value / prior_val
                    break

            target_prior = nearest_value(
                dates, values, target_end_date - pd.Timedelta(days=364), max_days=28
            )

            if ratio is not None and target_prior is not None:
                forecast = ratio * target_prior
            else:
                forecast = last_value
        else:
            # Long-lag: bounded cross-season ratio
            target_prior = nearest_value(
                dates, values, target_end_date - pd.Timedelta(days=364), max_days=28
            )
            last_prior = nearest_value(
                dates, values, last_date - pd.Timedelta(days=364), max_days=28
            )

            if target_prior is not None and last_prior is not None and last_prior > 0:
                ratio = min(max(last_value / last_prior, 0.5), 2.0)
                forecast = target_prior * ratio
            elif target_prior is not None:
                forecast = target_prior
            else:
                forecast = float(np.median(values.values))

    forecast = max(0.0, float(forecast))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```