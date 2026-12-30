

```python
#!/usr/bin/env python3
"""
Exact 52-Week Single-Week Analogue for weekly Texas influenza hospital admissions.

Mechanism: The primary signal is annual seasonality. Instead of averaging across
a ±14-day window (which mixes weeks at different points on the seasonal curve and
introduces systematic bias during steep rises or declines), we use the single
observation closest to the exact 52-week analogue date.

Steps:
1. Compute d0 = target_end_date - 364 days (exactly 52 weeks prior).
2. Search for a row where date == d0 exactly. If found, prediction = that row's admissions.
3. If no exact match, find the row minimizing |date - d0| subject to |date - d0| <= 7 days.
   If found, prediction = that row's admissions.
4. If no row within 7 days, fallback to the mean of the last min(4, len(df)) admissions values.
5. If history is empty, predict 0.
6. Clamp prediction to be finite and nonnegative.

Applicability: Best when the history contains an observation from the same season
approximately one year prior to the target date. Using a single week avoids the
bias introduced by averaging weeks at different seasonal phases, which the parent
(±14-day window) suffers from during steep seasonal transitions.

Material deviation: None. The implementation follows the planner instructions exactly.
"""

import json
import math
import os
from datetime import datetime, timedelta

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
        # Compute the 52-week analogue date (364 days = exactly 52 weeks)
        d0 = pd.Timestamp(target_end_date - timedelta(days=364))

        # Step 1: Look for exact match
        exact_mask = df["date"] == d0
        if exact_mask.any():
            prediction = float(df.loc[exact_mask, "admissions"].iloc[0])
        else:
            # Step 2: Find closest row within 7 days
            date_diff = (df["date"] - d0).dt.days.abs()
            mask_7 = date_diff <= 7

            if mask_7.any():
                # Among rows within 7 days, pick the one with minimum distance
                candidates = df[mask_7]
                candidate_diffs = (candidates["date"] - d0).dt.days.abs()
                best_idx = candidate_diffs.idxmin()
                prediction = float(df.loc[best_idx, "admissions"])
            else:
                # Step 3: Fallback to mean of last 4 observations (or fewer)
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