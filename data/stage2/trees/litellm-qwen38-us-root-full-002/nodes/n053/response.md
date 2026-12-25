

```python
"""
Long-lag near-window seasonal median.

Mechanism: For multi-month target lags (target_lag_days > 105), instead of
using a single 52-week prior target week value (which can be noisy), this
implementation uses the median of all released weeks within 7 days of the
prior-year target phase. This preserves the parent's seasonal-anchor plus
latest blend while reducing anchor variance.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute latest_date and latest_val.
5. Compute target_lag_days = (target_end_date - latest_date).days.
6. If target_lag_days > 105:
   a. anchor_date = target_end_date - 52 weeks
   b. near_window = rows where abs(date - anchor_date) <= 7 days
   c. If near_window nonempty: seasonal_val = median(near_window admissions)
   d. Else: seasonal_val = median in [target-56w, target-48w]
   e. If that's also empty: seasonal_val = None
   f. If seasonal_val is finite: prediction = 0.7 * seasonal_val + 0.3 * latest_val
   g. Else: prediction = latest_val
7. If target_lag_days <= 105: prediction = latest_val.
8. Clip to >= 0, replace nonfinite values, write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly. The short-lag
branch (target_lag_days <= 105) uses the naive latest value, consistent
with the parent's short-lag behavior.
"""

import json
import os
from datetime import timedelta

import pandas as pd
import numpy as np


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    # Read history
    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()

    if df.empty:
        prediction = 0.0
    else:
        # Latest observation
        latest_idx = df["date"].idxmax()
        latest_date = df.loc[latest_idx, "date"]
        latest_val = float(df.loc[latest_idx, "admissions"])

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days > 105:
            # Long-lag branch: near-window seasonal median
            anchor_date = target_end_date - timedelta(weeks=52)

            # Find all rows within 7 days of anchor_date
            day_diff = (df["date"] - anchor_date).dt.days.abs()
            near_window = df[day_diff <= 7]

            if not near_window.empty:
                seasonal_val = float(near_window["admissions"].median())
            else:
                # Fallback: median in [target-56w, target-48w]
                lower = target_end_date - timedelta(weeks=56)
                upper = target_end_date - timedelta(weeks=48)
                window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                if not window.empty:
                    seasonal_val = float(window["admissions"].median())
                else:
                    seasonal_val = None

            if seasonal_val is not None and np.isfinite(seasonal_val):
                prediction = 0.7 * seasonal_val + 0.3 * latest_val
            else:
                prediction = latest_val
        else:
            # Short-lag branch: use latest observation
            prediction = latest_val

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        if not df.empty:
            latest_idx = df["date"].idxmax()
            prediction = float(df.loc[latest_idx, "admissions"])
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```