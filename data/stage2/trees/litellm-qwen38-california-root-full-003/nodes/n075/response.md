

```python
"""
SWLY scaled by recent-to-last-year intensity ratio.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. If no rows remain, write 0.0.
3. Compute SWLY anchor: target_ly = target_end_date - 364 days.
   - If exact date match exists, use its admissions value.
   - Else, use median of rows within ±14 days of target_ly.
   - Else, use the admissions value of the row closest to target_ly.
   Call this swly_val.
4. If n < 2, write swly_val directly (fallback).
5. Compute recent_avg = mean of last min(4, n) admissions values.
6. Compute ly_anchor_date = last_observed_date - 364 days.
   Collect retained rows within ±14 days of ly_anchor_date.
   If non-empty, ly_recent_avg = their mean.
7. If ly_recent_avg > 0: prediction = swly_val * (recent_avg / ly_recent_avg).
   Else: prediction = swly_val.
8. Clamp to nonnegative finite float. Write to ./working/prediction.json.

Applicability: This approach works for both short-lag and long-lag origins.
It preserves the seasonal shape from last year while correcting for
inter-season intensity differences via a multiplicative ratio. When the
current season runs at a different intensity than last year, the ratio
scales the SWLY anchor up or down accordingly.

Deviation from parent: The parent uses EWA for short-lag (lag<=28) and pure
SWLY for long-lag. This implementation replaces both with a unified
SWLY-scaled approach that corrects for intensity differences in all cases,
preserving seasonal shape while adapting to current-season level.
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

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    n = len(df)

    # --- Edge case: no rows remain ---
    if n == 0:
        write_prediction(0.0)
        return

    # --- Step 3: Compute SWLY anchor ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    exact_mask = df["date"] == target_ly
    exact_rows = df[exact_mask]

    if len(exact_rows) >= 1:
        swly_val = float(exact_rows["admissions"].iloc[0])
    else:
        window_start = target_ly - pd.Timedelta(days=14)
        window_end = target_ly + pd.Timedelta(days=14)
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        in_window = df[mask]

        if len(in_window) >= 1:
            swly_val = float(in_window["admissions"].median())
        else:
            # Fallback: single closest observation to target_ly
            diffs = (df["date"] - target_ly).abs()
            idx = diffs.idxmin()
            swly_val = float(df["admissions"].iloc[idx])

    # --- Fallback: if n < 2, use swly_val directly ---
    if n < 2:
        pred = float(swly_val)
        if not np.isfinite(pred):
            pred = 0.0
        pred = max(0.0, pred)
        write_prediction(pred)
        return

    # --- Step 5: Compute recent_avg ---
    m = min(4, n)
    recent_avg = float(df["admissions"].iloc[-m:].mean())

    # --- Step 6: Compute ly_recent_avg ---
    last_observed_date = df["date"].iloc[-1]
    ly_anchor_date = last_observed_date - pd.Timedelta(days=364)

    window_start = ly_anchor_date - pd.Timedelta(days=14)
    window_end = ly_anchor_date + pd.Timedelta(days=14)
    mask = (df["date"] >= window_start) & (df["date"] <= window_end)
    ly_window = df[mask]

    if len(ly_window) >= 1:
        ly_recent_avg = float(ly_window["admissions"].mean())
    else:
        ly_recent_avg = 0.0

    # --- Step 7: Compute prediction ---
    if ly_recent_avg > 0:
        ratio = recent_avg / ly_recent_avg
        pred = swly_val * ratio
    else:
        pred = swly_val

    # --- Step 8: Clamp to nonnegative finite float ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```