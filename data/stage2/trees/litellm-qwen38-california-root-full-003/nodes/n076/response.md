

```python
"""
Lag-matched seasonal ratio for short-lag origins, with same-week-last-year
anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = (target_end_date - max_date).days.
3. If lag_days <= 28 (short-lag branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. Set ratio_span = lag_days (the actual gap between last observation
      and target, e.g., 14 for the standard case).
   c. Find val_a at date == target_ly and val_b at date == (target_ly - ratio_span).
   d. If both exist and val_b > 0: pred = last_obs * (val_a / val_b).
   e. Fallback: if either date is missing or val_b == 0, use persistence (last_obs).
4. If lag_days > 28 (long-lag seasonal anchor branch, unchanged from parent):
   a. Compute target_ly = target_end_date - 364 days.
   b. If any retained row has date exactly equal to target_ly, write the
      median of its admissions.
   c. If no exact date, collect retained rows within ±14 days of target_ly
      and write their median.
   d. If that set is empty, write the admission value of the retained row
      closest to target_ly.

Applicability: For short-lag origins (typically 14-day gap), the last
observation is close to the target but may be in a growth/decay phase.
The seasonal ratio from last year's same calendar position, matched to the
actual prediction horizon (lag_days), captures the cumulative seasonal
change expected over that span, improving over a fixed 1-week ratio which
undershoots during rapid growth phases.

Deviation from parent: The parent uses a fixed 7-day ratio span
(val_a/val_b where val_b is 7 days before target_ly). This implementation
sets ratio_span = lag_days, so for the standard 14-day gap the ratio spans
2 weeks of last year's season, better matching the actual prediction
horizon. The long-lag branch is unchanged.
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

    # --- Compute lag_days ---
    max_date = df["date"].iloc[-1]
    lag_days = (target_end_date - max_date).days

    last_obs = float(df["admissions"].iloc[-1])

    if lag_days <= 28:
        # --- Short-lag seasonal ratio branch (lag-matched span) ---
        if lag_days <= 0:
            # Target is at or before the last observation; use persistence
            pred = last_obs
        else:
            target_ly = target_end_date - pd.Timedelta(days=364)
            ratio_span = lag_days  # Match the ratio span to the actual gap
            target_ly_prev = target_ly - pd.Timedelta(days=ratio_span)

            # Search for exact date matches
            val_a = None  # admissions at target_ly
            val_b = None  # admissions at target_ly - ratio_span

            mask_a = df["date"] == target_ly
            if mask_a.any():
                val_a = float(df.loc[mask_a, "admissions"].iloc[0])

            mask_b = df["date"] == target_ly_prev
            if mask_b.any():
                val_b = float(df.loc[mask_b, "admissions"].iloc[0])

            if val_a is not None and val_b is not None and val_b > 0:
                pred = last_obs * (val_a / val_b)
            else:
                # Fallback: persistence
                pred = last_obs
    else:
        # --- Long-lag seasonal anchor branch (same as parent) ---
        target_ly = target_end_date - pd.Timedelta(days=364)

        # Check for exact date match first
        exact_mask = df["date"] == target_ly
        exact_rows = df[exact_mask]

        if len(exact_rows) >= 1:
            pred = float(exact_rows["admissions"].median())
        else:
            # Collect rows within ±14 days of target_ly
            window_start = target_ly - pd.Timedelta(days=14)
            window_end = target_ly + pd.Timedelta(days=14)
            mask = (df["date"] >= window_start) & (df["date"] <= window_end)
            in_window = df[mask]

            if len(in_window) >= 1:
                pred = float(in_window["admissions"].median())
            else:
                # Fallback: single closest observation to target_ly
                diffs = (df["date"] - target_ly).abs()
                idx = diffs.idxmin()
                pred = float(df["admissions"].iloc[idx])

    # --- Ensure finite and nonnegative ---
    pred = float(pred)
    if not np.isfinite(pred):
        pred = 0.0
    pred = max(0.0, pred)

    write_prediction(pred)


if __name__ == "__main__":
    main()
```