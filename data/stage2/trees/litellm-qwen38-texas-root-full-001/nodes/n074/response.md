

```python
#!/usr/bin/env python3
"""
Lag-aware recent-season median for 14-day lag origins.

Mechanism:
- For origins where the latest released observation is within 14 days of
  target_end_date, the current-season admissions carry the most recent level
  signal. We use the median of the last min(3, len) released values as a
  stable short-horizon estimate.
- For longer-lag origins, we fall back to the seasonal analogue: the
  observation closest to target_end_date - 364 days (exactly 52 weeks prior),
  with linear interpolation when the exact date is missing.

Steps:
1. Read task.json and history.csv; keep rows with date <= issue_date, sort by date.
2. If empty, prediction = 0.
3. Let last_date = max date in filtered history.
4. If (target_end_date - last_date).days <= 14:
   - prediction = median of last min(3, len(df)) admissions values.
5. Else (long-lag branch):
   - d0 = target_end_date - 364 days.
   - If exact row at d0 exists, use its admissions.
   - Else find prev row (date < d0, within 7 days) and next row (date > d0, within 7 days).
   - If both exist: linearly interpolate (guard against zero denominator).
   - If only one side exists: use that row's admissions.
   - If none within 7 days: use mean of last min(4, len(df)) admissions.
6. Clamp to finite nonnegative.

Applicability: The 28 of 35 validation origins have a 14-day lag between the
latest observation and target_end_date. In those cases, recent current-season
values (e.g., 182 on 2024-11-09) are far more informative than the prior-year
analogue (e.g., 534 on 2023-11-25), which was the parent's sole signal.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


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
        last_date = df["date"].iloc[-1]
        lag_days = (pd.Timestamp(target_end_date) - last_date).days

        if lag_days <= 14:
            # Short-lag branch: median of last min(3, len) values
            n = min(3, len(df))
            prediction = float(np.median(df["admissions"].tail(n).values))
        else:
            # Long-lag branch: seasonal analogue
            d0 = pd.Timestamp(target_end_date - timedelta(days=364))

            # Step 1: Look for exact match
            exact_mask = df["date"] == d0
            if exact_mask.any():
                prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
            else:
                # Find prev row: largest date < d0 within 7 days
                prev_mask = (df["date"] < d0) & ((d0 - df["date"]).dt.days <= 7)
                # Find next row: smallest date > d0 within 7 days
                next_mask = (df["date"] > d0) & ((df["date"] - d0).dt.days <= 7)

                prev_exists = prev_mask.any()
                next_exists = next_mask.any()

                if prev_exists and next_exists:
                    prev_row = df[prev_mask].iloc[-1]  # closest to d0 from below
                    next_row = df[next_mask].iloc[0]   # closest to d0 from above
                    denom = (next_row["date"] - prev_row["date"]).days
                    if denom != 0:
                        frac = (d0 - prev_row["date"]).days / denom
                        prediction = float(
                            prev_row["admissions"]
                            + frac * (next_row["admissions"] - prev_row["admissions"])
                        )
                    else:
                        prediction = float(
                            (prev_row["admissions"] + next_row["admissions"]) / 2.0
                        )
                elif prev_exists:
                    prediction = float(df[prev_mask].iloc[-1]["admissions"])
                elif next_exists:
                    prediction = float(df[next_mask].iloc[0]["admissions"])
                else:
                    # Fallback: mean of last min(4, len) values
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