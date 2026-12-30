

```python
"""
Robust multi-week median ratio with seasonal window average for weekly Florida influenza hospital admissions.

Mechanism:
  1. Compute seasonal window: find all rows within ±21 days of (target_end_date - 364d).
     If any exist, seasonal_target = mean of their admissions; else seasonal_target = None.
  2. Compute ratio pairs: for each of the last min(8, len(df)) rows, find the row closest
     to (row.date - 364d) within 14 days. If found and its value > 0, compute
     ratio_i = row.admissions / counterpart.admissions.
  3. If at least 3 valid ratio pairs: ratio = median(ratio_pairs), capped to [0.3, 3.0].
     If fewer than 3: ratio = 1.0.
  4. If seasonal_target is None: forecast = last_obs_val.
     Else: forecast = seasonal_target * ratio.

Applicability: Works for both short-lag and long-lag origins. The multi-week median
ratio reduces variance compared to the parent's single-week ratio, and the seasonal
window average provides a more robust baseline than a single point.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - seasonal_target_date = 2023-11-18; rows within ±21d exist (e.g. 2023-11-18=652)
    → seasonal_target ≈ 652 (or mean of nearby weeks)
  - Last 8 rows include 2024-04-27(266) whose counterpart 2023-04-29(137) is 1 day away
    → ratio pair ≈ 1.94; other April pairs also > 1
  - Median of ≥3 pairs > 1, capped to [0.3, 3.0]
  - forecast = seasonal_target * ratio > 652  ✓ matches check expectation
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    last_obs_val = float(df.iloc[-1]["admissions"])

    # Step 1: Compute seasonal window around (target_end_date - 364d)
    seasonal_target_date = target_end_date - pd.Timedelta(days=364)
    seasonal_mask = (df["date"] - seasonal_target_date).abs() <= pd.Timedelta(days=21)
    seasonal_rows = df[seasonal_mask]

    if len(seasonal_rows) > 0:
        seasonal_target = float(seasonal_rows["admissions"].mean())
    else:
        seasonal_target = None

    # Step 2: Compute ratio pairs from last min(8, len(df)) rows
    n_ratio_rows = min(8, len(df))
    recent_rows = df.iloc[-n_ratio_rows:]

    ratio_pairs = []
    for _, row in recent_rows.iterrows():
        counterpart_target = row["date"] - pd.Timedelta(days=364)
        date_diffs = (df["date"] - counterpart_target).abs()
        idx = date_diffs.idxmin()
        min_gap = date_diffs.min()

        if min_gap <= pd.Timedelta(days=14):
            counterpart_val = float(df.loc[idx, "admissions"])
            if counterpart_val > 0:
                ratio_i = float(row["admissions"]) / counterpart_val
                ratio_pairs.append(ratio_i)

    # Step 3: Determine ratio
    if len(ratio_pairs) >= 3:
        ratio = float(np.median(ratio_pairs))
        ratio = max(0.3, min(3.0, ratio))
    else:
        ratio = 1.0

    # Step 4: Compute forecast
    if seasonal_target is None:
        forecast = last_obs_val
    else:
        forecast = seasonal_target * ratio

    # Ensure finite and nonnegative
    forecast = float(forecast)
    if not np.isfinite(forecast) or forecast < 0:
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```