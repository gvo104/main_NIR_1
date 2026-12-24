

```python
"""
Short-lag damped trend with seasonal fallback for weekly US influenza hospital admissions.

Mechanism:
- When target_end_date is within ~3 weeks (<=21 days) of the latest released observation,
  recent week-over-week momentum is a stronger signal than the raw 52-week prior.
  A damped linear trend (damping factor 0.5) extrapolated to target_end_date is used.
- When target_lag_days > 21, fall back to the parent's 52-week seasonal anchor:
  exact target_end_date - 52 weeks, else nearest within 7 days, else median in
  [target-56w, target-48w], else latest value.

Steps:
1. Read task.json and history.csv; parse dates; keep finite rows with date <= issue_date.
2. If empty, prediction = 0.
3. Compute target_lag_days = (target_end_date - latest_date).days.
4. If target_lag_days <= 21 (short branch):
   a. Take last m = min(6, max(3, len(df))) rows (capped by actual length).
   b. If fewer than 2 rows, prediction = latest_val.
   c. Fit least-squares line with x = (date - latest_date).days / 7, y = admissions.
   d. prediction = latest_val + 0.5 * slope * (target_lag_days / 7).
5. If target_lag_days > 21 (seasonal branch): use parent's 52-week anchor logic.
6. Clip to >= 0, write prediction.json.

Applicability: All 35 rolling forecast origins. Minimum data: 1 row.
Deviation: None; implements the planner direction exactly.
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = pd.Timestamp(task["issue_date"])

    df = pd.read_csv("./input/history.csv")
    df["date"] = pd.to_datetime(df["date"])

    # Keep finite rows with date <= issue_date
    df = df[df["date"] <= issue_date].copy()
    df = df[np.isfinite(df["admissions"])].copy()
    df = df.sort_values("date").reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        latest_date = df["date"].max()
        latest_val = float(df.loc[df["date"] == latest_date, "admissions"].iloc[0])
        target_lag_days = (target_end_date - latest_date).days

        if target_lag_days <= 21:
            # Short-lag damped trend branch
            m = min(6, max(3, len(df)))
            m = min(m, len(df))  # cap by actual available rows
            recent = df.tail(m).reset_index(drop=True)

            if len(recent) < 2:
                prediction = latest_val
            else:
                x = ((recent["date"] - latest_date).dt.days / 7.0).values
                y = recent["admissions"].values.astype(float)

                # Least squares: y = a + b*x
                x_mean = x.mean()
                y_mean = y.mean()
                Sxx = ((x - x_mean) ** 2).sum()
                Sxy = ((x - x_mean) * (y - y_mean)).sum()

                if Sxx == 0:
                    prediction = latest_val
                else:
                    slope = Sxy / Sxx
                    prediction = latest_val + 0.5 * slope * (target_lag_days / 7.0)
                    if not np.isfinite(prediction):
                        prediction = latest_val
        else:
            # Seasonal fallback branch (parent logic)
            anchor_date = target_end_date - timedelta(weeks=52)

            exact = df[df["date"] == anchor_date]
            if not exact.empty:
                prediction = float(exact.iloc[0]["admissions"])
            else:
                day_diff = (df["date"] - anchor_date).dt.days.abs()
                candidates = df[day_diff <= 7]
                if not candidates.empty:
                    best_idx = day_diff[candidates.index].idxmin()
                    prediction = float(df.loc[best_idx, "admissions"])
                else:
                    lower = target_end_date - timedelta(weeks=56)
                    upper = target_end_date - timedelta(weeks=48)
                    window = df[(df["date"] >= lower) & (df["date"] <= upper)]
                    if not window.empty:
                        prediction = float(window["admissions"].median())
                    else:
                        prediction = latest_val

    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```