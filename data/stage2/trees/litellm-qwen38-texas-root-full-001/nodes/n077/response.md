

```python
#!/usr/bin/env python3
"""
Long-gap seasonal anchor guard for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is the 52-week seasonal analogue (last year's value
at the same point in the season). When the latest released observation is far from
the target (gap > 112 days), the out-of-season ratio is a weak predictor of next
winter, so we use only the seasonal anchor without scaling. When the gap is <= 112
days, we use the parent's ratio rule to scale the anchor by the current season's
relative intensity.

Steps:
1. Read task.json and history.csv; parse dates, sort ascending, keep dates <= issue_date.
2. If history is empty, write prediction 0 and stop.
3. Compute latest_date = max(date) and gap = (target_end_date - latest_date).days.
4. Compute A at target_end_date - 364 by exact match then nearest within 7 days;
   if none, A = mean of last min(4, len) admissions.
5. If gap > 112, set prediction = A (no ratio computed).
6. If gap <= 112, use the parent ratio rule: scan rows from latest to oldest,
   find the first row whose prior value at date-364 (exact or within 7 days) is
   positive, set ratio = current/prior, and prediction = ratio * A.
   If no valid ratio, prediction = A.
7. Clamp nonfinite or negative prediction to 0.
8. Write the JSON object with key prediction to ./working/prediction.json.

Applicability: The long-gap guard prevents the use of a spring ratio (e.g.,
April/May values) to predict a winter target (e.g., November/December), which
would be a poor proxy for seasonal intensity. For short gaps, the ratio remains
useful as a same-season intensity indicator.

Control trace (long_lag case):
- target_end_date=2024-11-16, latest_date=2024-04-27, gap=203 > 112
- d0 = 2024-11-16 - 364 = 2023-11-18, A = 373
- prediction = 373.0 (no ratio applied)
"""

import json
import math
import os
from datetime import datetime, timedelta

import pandas as pd


def find_value_at_date(df, target_date, tol_days=7):
    """Find the admissions value at target_date (exact or within tol_days)."""
    mask_exact = df["date"] == target_date
    if mask_exact.any():
        return float(df.loc[mask_exact, "admissions"].iloc[0])

    date_diff = (df["date"] - target_date).dt.days.abs()
    mask_tol = date_diff <= tol_days
    if mask_tol.any():
        closest_idx = date_diff[mask_tol].idxmin()
        return float(df.loc[closest_idx, "admissions"])

    return None


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = datetime.strptime(task["target_end_date"], "%Y-%m-%d")
    issue_date = datetime.strptime(task["issue_date"], "%Y-%m-%d")

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df = df[df["date"] <= pd.Timestamp(issue_date)].reset_index(drop=True)

    if len(df) == 0:
        prediction = 0.0
    else:
        # Compute gap between latest observation and target
        latest_date = df["date"].max()
        gap = (pd.Timestamp(target_end_date) - latest_date).days

        # Compute A: 52-week seasonal anchor
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))
        A = find_value_at_date(df, d0, tol_days=7)

        if A is None:
            last_n = min(4, len(df))
            A = float(df["admissions"].tail(last_n).mean())

        # Long-gap guard: if gap > 112, use A directly without ratio
        if gap > 112:
            prediction = A
        else:
            # Parent ratio rule: find first valid ratio from most recent
            ratio = None
            for i in range(len(df) - 1, -1, -1):
                r_date = df.loc[i, "date"]
                R = float(df.loc[i, "admissions"])
                r_analogue = r_date - pd.Timedelta(days=364)
                R_a = find_value_at_date(df, r_analogue, tol_days=7)
                if R_a is not None and R_a > 0:
                    ratio = R / R_a
                    break

            if ratio is not None:
                prediction = ratio * A
            else:
                prediction = A

    # Clamp to finite nonnegative
    if not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```