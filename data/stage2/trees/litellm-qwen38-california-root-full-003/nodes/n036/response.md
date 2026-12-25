

```python
"""
Exponentially Weighted Recent Average for Short-Lag Origins with seasonal
anchor for long-lag origins.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort, and retain rows with
   date <= min(issue_date, target_end_date).
2. Compute lag_days = target_end_date - max(retained dates).
3. If lag_days <= 28 (short-lag branch):
   a. Take the last min(4, n) retained observations in chronological order.
   b. Compute EWA with decay factor 0.7: assign weights [0.7^(k-1) for k in
      1..m] where m is the number of observations (most recent gets weight
      1.0, next 0.7, etc.), normalize weights to sum to 1, and compute the
      weighted sum of admissions.
   c. Fallback: if n < 2, use the single available value. If n == 0, write 0.0.
4. Otherwise (long-lag seasonal branch):
   a. Compute target_ly = target_end_date - 364 days.
   b. If any retained row has date exactly equal to target_ly, write the
      median of its admissions (exact same-week-last-year anchor).
   c. If no exact date, collect retained rows within ±14 days of target_ly
      and write their median.
   d. If that set is empty, write the admission value of the retained row
      closest to target_ly.

Applicability: Designed for origins where the last released observation
lags target_end_date by up to 28 days (short-lag) or more (long-lag seasonal).
The EWA smooths single-week anomalies on short-lag origins while the seasonal
anchor provides a stable signal for long-lag origins.

Deviation from parent: The parent uses only the last observation for
short-lag origins. This implementation replaces that with an exponentially
weighted average of the last 4 observations (decay 0.7), which smooths
single-week anomalies while retaining responsiveness to the current level.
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

    # --- Short-lag branch: lag_days <= 28 ---
    if lag_days <= 28:
        # Take the last min(4, n) observations in chronological order
        m = min(4, n)
        recent = df["admissions"].iloc[-m:].values  # chronological order

        if m == 1:
            pred = float(recent[0])
        else:
            # Weights: most recent gets 0.7^0 = 1.0, next 0.7^1, etc.
            # recent is in chronological order, so recent[-1] is most recent
            # For index i (0-based from oldest), weight = 0.7^(m-1-i)
            weights = np.array([0.7 ** (m - 1 - i) for i in range(m)])
            # weights[0] = 0.7^(m-1) (oldest), weights[-1] = 0.7^0 = 1.0 (most recent)
            weights = weights / weights.sum()
            pred = float(np.dot(weights, recent))
    else:
        # --- Long-lag seasonal branch ---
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