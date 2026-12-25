

```python
"""
Same Week Last Year (SWLY) anchor for all lag regimes.

Mechanism:
1. Read ./input/task.json and ./input/history.csv. Parse dates, sort
   ascending, and retain rows with date <= min(issue_date, target_end_date).
2. If no rows remain, write 0.0.
3. Compute target_ly = target_end_date - 364 days (one calendar year,
   accounting for leap years since 364 = 52 weeks).
4. Check for exact date match: if any retained row has date == target_ly,
   set prediction to that row's admissions value.
5. If no exact match, collect retained rows with date within
   [target_ly - 14 days, target_ly + 14 days]. If non-empty, set
   prediction to their median.
6. If that set is empty, find the retained row whose date is closest to
   target_ly (minimum absolute difference) and use its admissions value.
7. Clamp to nonnegative finite float. Write to ./working/prediction.json.

Applicability: Designed for all forecast origins regardless of the lag
between the last available observation and target_end_date. The epidemic
position (same week last year) is the dominant predictive signal for flu
admissions at both short and long lead times. The EWA of recent
observations over-smooths the seasonal signal and underestimates
peak-season values, which caused a ~187-point MAE regression in the
parent when EWA replaced SWLY for short-lag origins.

Deviation from parent: The parent uses EWA (exponentially weighted
average of last 4 observations) for short-lag origins (lag_days <= 28)
and SWLY for long-lag origins. This implementation removes the short-lag
branch entirely and uses the SWLY mechanism for all origins, since the
seasonal anchor is the dominant signal across all lag regimes.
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

    # --- Compute target_ly: same week last year (52 weeks = 364 days) ---
    target_ly = target_end_date - pd.Timedelta(days=364)

    # --- Step 4: Check for exact date match ---
    exact_mask = df["date"] == target_ly
    exact_rows = df[exact_mask]

    if len(exact_rows) >= 1:
        pred = float(exact_rows["admissions"].median())
    else:
        # --- Step 5: Collect rows within ±14 days of target_ly ---
        window_start = target_ly - pd.Timedelta(days=14)
        window_end = target_ly + pd.Timedelta(days=14)
        mask = (df["date"] >= window_start) & (df["date"] <= window_end)
        in_window = df[mask]

        if len(in_window) >= 1:
            pred = float(in_window["admissions"].median())
        else:
            # --- Step 6: Fallback to closest observation to target_ly ---
            diffs = (df["date"] - target_ly).abs()
            idx = diffs.idxmin()
            pred = float(df["admissions"].iloc[idx])

    # --- Step 7: Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```