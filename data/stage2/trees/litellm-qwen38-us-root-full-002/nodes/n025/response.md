

```python
"""
Conservative long-lag seasonal blend.

Mechanism: For multi-month target lags (target_lag_days > 105), the 52-week
prior target week provides the correct seasonal phase, but the raw prior-year
value may not fully reflect the current season's intensity. Instead of the
parent's ratio-based scaling (which overshoots when spring intensity
differences do not persist to November), this implementation uses a fixed
0.7/0.3 weighted blend of the seasonal anchor and the naive latest value.

Steps:
1. Read task.json for target_end_date and issue_date.
2. Read history.csv, parse dates, keep rows with date <= issue_date and finite admissions.
3. If empty, prediction = 0.
4. Compute seasonal_val: exact target_end_date - 52 weeks, else nearest within 7 days,
   else median in [target-56w, target-48w], else latest_val.
5. Compute target_lag_days = (target_end_date - latest_date).days.
6. If target_lag_days > 105:
   prediction = 0.7 * seasonal_val + 0.3 * latest_val
   (If seasonal_val is None, prediction = latest_val.)
7. If target_lag_days <= 105: prediction = latest_val.
8. Clip to >= 0 and write prediction.json.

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


def find_value_near_date(df, target_date, max_days=7):
    """Find admissions value at exact date or nearest within max_days."""
    exact = df[df["date"] == target_date]
    if not exact.empty:
        return float(exact.iloc[0]["admissions"])
    day_diff = (df["date"] - target_date).dt.days.abs()
    candidates = df[day_diff <= max_days]
    if not candidates.empty:
        best_idx = day_diff[candidates.index].idxmin()
        return float(df.loc[best_idx, "admissions"])
    return None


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
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"].idxmax(), "admissions"])

        # Compute seasonal_val (52-week anchor)
        anchor_date = target_end_date - timedelta(weeks=52)
        seasonal_val = find_value_near_date(df, anchor_date, max_days=7)

        if seasonal_val is None:
            # Median of rows between target - 56 weeks and target - 48 weeks
            lower = target_end_date - timedelta(weeks=56)
            upper = target_end_date - timedelta(weeks=48)
            window = df[(df["date"] >= lower) & (df["date"] <= upper)]
            if not window.empty:
                seasonal_val = float(window["admissions"].median())
            else:
                seasonal_val = None

        # Compute target lag in days
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days > 105:
            # Long-lag branch: conservative blend
            if seasonal_val is not None:
                prediction = 0.7 * seasonal_val + 0.3 * latest_val
            else:
                prediction = latest_val
        else:
            # Short-lag branch: use latest observation
            prediction = latest_val

    # Ensure finite and nonnegative
    if not np.isfinite(prediction):
        if not df.empty:
            prediction = float(df.loc[df["date"].idxmax(), "admissions"])
        else:
            prediction = 0.0

    prediction = max(0.0, float(prediction))

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```