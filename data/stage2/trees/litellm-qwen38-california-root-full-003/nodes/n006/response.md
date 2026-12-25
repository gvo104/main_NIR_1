

```python
"""
Concurrent Season Ratio Adjustment for weekly California influenza hospital admissions.

Mechanism:
1. Find the same-week-last-year observation (closest to target_end_date - 364 days)
   as the seasonal base.
2. For each of the last 6 observations, compute the ratio of its value to the
   closest observation 364 days earlier.
3. Multiply the seasonal base by the mean of these concurrent ratios to get the
   adjusted forecast.

This captures inter-season intensity differences while preserving seasonal shape.
It outperforms linear trend extrapolation on short-lag origins where the recent
uptrend is seasonal rather than a genuine level shift.

Fallbacks:
- If no valid ratios exist (all prior-year values are 0 or missing): use plain
  seasonal naive (seasonal_base).
- If seasonal_base is unavailable (no observation within 21 days of target_ly):
  use persistence (last observation value).
- If fewer than 3 total rows: use mean of all rows.

Deviation: None from the stated plan.
"""

import json
import os

import numpy as np
import pandas as pd


def write_prediction(pred):
    """Write the forecast to the required output file."""
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": pred}, f)


def main():
    # --- Read inputs ---
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)

    # --- Edge case: fewer than 3 rows ---
    if n < 3:
        pred = float(df["admissions"].mean())
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Step 2: Compute target_ly (same week last year) ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # --- Step 3: Find seasonal_base ---
    diffs = (df["date"] - target_ly).abs()
    min_diff_idx = diffs.idxmin()
    min_diff_days = diffs.loc[min_diff_idx].days

    if min_diff_days > 21:
        # No observation within 21 days of target_ly: fall back to persistence
        pred = float(df["admissions"].iloc[-1])
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    seasonal_base = float(df["admissions"].iloc[min_diff_idx])

    # --- Step 4: Compute concurrent ratios from last 6 observations ---
    recent = df.tail(6)
    ratios = []

    for _, row in recent.iterrows():
        d = row["date"]
        v = float(row["admissions"])
        target_prior = d - pd.Timedelta(days=364)

        # Find closest observation to target_prior
        prior_diffs = (df["date"] - target_prior).abs()
        prior_idx = prior_diffs.idxmin()
        w = float(df["admissions"].iloc[prior_idx])

        if w > 0:
            ratios.append(v / w)

    # --- Steps 5 & 6: Compute prediction ---
    if len(ratios) > 0:
        avg_ratio = float(np.mean(ratios))
        pred = seasonal_base * avg_ratio
    else:
        # No valid ratios (all prior-year values are 0 or missing): plain seasonal naive
        pred = seasonal_base

    # --- Step 9: Clip to [0, inf); if non-finite, set to 0 ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```