

```python
"""
YoY intensity ratio for long-lag seasonal forecasting of weekly Florida influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse dates, sort by date.
  2. Compute lag_days = (target_end_date - last_observed_date).days.
  3. If lag_days <= 28: prediction = last_val (short-lag persistence).
  4. If lag_days > 28 (long-lag branch):
     (a) Compute seasonal_date = target_end_date - 364 days.
         Find rows within ±21 days of seasonal_date; seasonal_median = their median.
         Fallback: expand to ±35 days, else use last_val.
     (b) Compute YoY intensity ratio:
         - Take last 4 rows of history.
         - For each, find the closest row to (that_date - 364 days) within ±14 days.
         - ratio = mean(current 4 values) / mean(matched last-year values).
         - Cap ratio to [0.5, 2.0].
         - Fallback: if no matched last-year rows or mean_lastyear <= 0, ratio = 1.0.
     (c) prediction = capped_ratio * seasonal_median.
  5. Ensure finite and nonnegative; else 0.

Rationale:
  The current season's spring level relative to last year's spring captures a year-to-year
  intensity multiplier. Scaling the robust seasonal median by this ratio adjusts for seasons
  that are stronger or weaker than last year. For example, if this year's flu is ~2x last
  year's in spring (266 vs 137), the November forecast should reflect that, reducing
  systematic under- or over-prediction on long-lag origins.

Control trace (issue_date=2024-11-06, target_end_date=2024-11-16):
  - Last row: 2024-04-27, admissions=266
  - lag_days = 203 > 28 → long-lag branch
  - seasonal_date = 2023-11-18; closest row is 2023-11-18 (652)
  - Last 4 rows: 2024-04-06(314), 2024-04-13(328), 2024-04-20(243), 2024-04-27(266)
  - mean_current = 287.75
  - Matched last-year includes 2023-04-29(137) for the 2024-04-27 row
  - ratio > 1 (capped at 2.0)
  - prediction = capped_ratio * 652 > 652 ✓
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open("./input/task.json") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    last_date = df.iloc[-1]["date"]
    last_val = float(df.iloc[-1]["admissions"])

    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: persistence
        prediction = last_val
    else:
        # Long-lag branch: seasonal median with YoY intensity ratio

        # (a) Seasonal median
        seasonal_date = target_end_date - pd.Timedelta(days=364)

        mask_21 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=21)
        if mask_21.any():
            seasonal_median = float(df.loc[mask_21, "admissions"].median())
        else:
            mask_35 = (df["date"] - seasonal_date).abs() <= pd.Timedelta(days=35)
            if mask_35.any():
                seasonal_median = float(df.loc[mask_35, "admissions"].median())
            else:
                seasonal_median = last_val

        # (b) YoY intensity ratio from last 4 rows
        last_4 = df.tail(4)
        current_vals = []
        lastyear_vals = []

        for _, row in last_4.iterrows():
            current_vals.append(float(row["admissions"]))
            target_ly_date = row["date"] - pd.Timedelta(days=364)
            diffs = (df["date"] - target_ly_date).abs()
            min_idx = diffs.idxmin()
            min_gap = diffs.min()
            if min_gap <= pd.Timedelta(days=14):
                lastyear_vals.append(float(df.loc[min_idx, "admissions"]))

        if lastyear_vals and np.mean(lastyear_vals) > 0:
            mean_current = np.mean(current_vals)
            mean_lastyear = np.mean(lastyear_vals)
            ratio = mean_current / mean_lastyear
            ratio = float(np.clip(ratio, 0.5, 2.0))
        else:
            ratio = 1.0

        # (c) Final prediction
        prediction = ratio * seasonal_median

    prediction = float(prediction)
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```