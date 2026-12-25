

```python
"""
Weighted recent-3 average for short-lag with seasonal fallback for weekly
California influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Retain only rows with date <= min(issue_date, target_end_date) to ensure
   no future or unreleased observations are used.
3. If no rows remain, write 0.0.
4. Compute lag_days = target_end_date - max(retained date).
5. If lag_days <= 28 days: take the last 3 retained observations (or fewer
   if <3 rows exist). Compute weighted sum with weights [0.5, 0.35, 0.15]
   applied from most recent to oldest. If only 2 rows, use weights
   [0.6, 0.4]. If only 1 row, use that value.
6. Otherwise (long gap): compute target_ly = target_end_date - 364 days,
   collect retained rows within ±14 days of target_ly, and write their
   median. If no rows fall in that window, write the admission value of
   the retained row closest to target_ly.
7. If the final value is nonfinite or negative, write 0.0.

Applicability: The short-lag branch (<=28 days) uses a weighted average of
the most recent 3 observations to reduce week-to-week noise while remaining
responsive to the current level. The seasonal fallback handles long gaps
where the latest observation is too stale to be informative about the
target week.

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

    issue_date = pd.Timestamp(task["issue_date"])
    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Filter: retain only rows with date <= min(issue_date, target_end_date) ---
    cutoff = min(issue_date, target_end_date)
    df = df[df["date"] <= cutoff].reset_index(drop=True)

    # --- Edge case: no rows remain ---
    if len(df) == 0:
        write_prediction(0.0)
        return

    # --- Compute lag_days ---
    last_date = df["date"].iloc[-1]
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: weighted average of last up to 3 observations
        n = len(df)
        if n >= 3:
            v1 = float(df["admissions"].iloc[-1])   # most recent
            v2 = float(df["admissions"].iloc[-2])
            v3 = float(df["admissions"].iloc[-3])
            pred = 0.5 * v1 + 0.35 * v2 + 0.15 * v3
        elif n == 2:
            v1 = float(df["admissions"].iloc[-1])
            v2 = float(df["admissions"].iloc[-2])
            pred = 0.6 * v1 + 0.4 * v2
        else:  # n == 1
            pred = float(df["admissions"].iloc[-1])
    else:
        # Long-lag branch: seasonal fallback
        target_ly = target_end_date - pd.Timedelta(days=364)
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