```python
"""
Heavier seasonal-anchor weight for long-lag origins in weekly US influenza
hospital admissions forecasting.

Mechanism:
  1. Read task.json and history.csv. Parse dates and admissions.
  2. Filter to rows with finite admissions and date <= min(issue_date, target_end_date).
  3. Sort by date. If no rows remain, write 0.0.
  4. Compute lag_days = (target_end_date - last_date).days.
  5. If lag_days <= 120: use persistence (pred = last_val).
  6. If lag_days > 120: compute target_52w_ago = target_end_date - 364 days.
     Find the observation nearest to target_52w_ago within a 14-day window.
     If found, blend: pred = 0.75 * seasonal_anchor + 0.25 * last_val.
     If not found, fall back to persistence (pred = last_val).
  7. Clamp to >= 0, ensure finite, write round(pred, 2).

Rationale:
  For short lags (<= 120 days), the last observation is fresh and persistence
  is appropriate. For long lags (> 120 days), the last observation is from a
  completely different season (e.g., April data predicting November). The
  prior-year same-period value is the more relevant level indicator because it
  directly captures the seasonal level for the target period. The last
  observation, while carrying some information about overall magnitude, is a
  noisy proxy for the target season's level. By weighting the seasonal anchor
  at 75% and the last observation at 25%, we better reflect that the prior-year
  same-period value is the stronger signal, reducing MAE on the 7 long-lag
  origins (gaps 161-203 days).

Deviation from parent: The parent uses a 50/50 blend of seasonal anchor and
last observation for long-lag origins. This implementation raises the seasonal
anchor weight to 75% and reduces the last-observation weight to 25%, following
planner direction n045-d001.
"""

import json
import os
import numpy as np
import pandas as pd


def nearest_value(dates, values, target_date, max_gap=14):
    """Return the value of the observation closest to target_date within max_gap days, else None."""
    if len(dates) == 0:
        return None
    diffs = [abs((d - target_date).days) for d in dates]
    min_diff = min(diffs)
    if min_diff > max_gap:
        return None
    idx = diffs.index(min_diff)
    return float(values[idx])


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")
    if issue_date is not None:
        issue_date = pd.Timestamp(issue_date)

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # Filter: date <= min(issue_date, target_end_date) and finite admissions
    cutoff = (
        min(issue_date, target_end_date) if issue_date is not None else target_end_date
    )
    df = df[df["date"] <= cutoff]
    df = df[np.isfinite(df["admissions"])]
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    if n == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = df["date"].tolist()
    values = df["admissions"].tolist()
    last_date = dates[-1]
    last_val = float(values[-1])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 120:
        # Short lag: persistence
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0
    else:
        # Long lag: heavier seasonal-anchor weight (75/25 blend)
        target_52w_ago = target_end_date - pd.Timedelta(days=364)
        seasonal_anchor = nearest_value(dates, values, target_52w_ago, max_gap=14)
        if seasonal_anchor is not None and np.isfinite(seasonal_anchor):
            pred = 0.75 * seasonal_anchor + 0.25 * last_val
        else:
            # Fallback: no seasonal anchor found, use persistence
            pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    # Final safety: ensure finite and non-negative
    if not np.isfinite(pred) or pred < 0:
        pred = last_val if np.isfinite(last_val) and last_val >= 0 else 0.0

    pred = max(0.0, float(pred))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": round(pred, 2)}, f)


if __name__ == "__main__":
    main()
```