

```python
"""
Seasonal ratio scaling for short-lag with seasonal median fallback for
weekly California influenza hospital admissions.

Mechanism:
1. Read task.json and history.csv. Parse dates, sort by date.
2. Retain only rows with date <= min(issue_date, target_end_date).
3. If no rows remain, write 0.0.
4. Compute lag_days = (target_end_date - last_retained_date).days.
5. If lag_days <= 28:
   a) target_ly = target_end_date - 364 days. Find retained row closest
      to target_ly within ±14 days; call its value ly_target.
   b) recent_ly_date = last_retained_date - 364 days. Find retained row
      closest to recent_ly_date within ±14 days; call its value ly_recent.
   c) If both ly_target and ly_recent exist and ly_recent > 0:
      forecast = ly_target * (last_retained_admissions / ly_recent).
   d) Fallback: pure persistence (last_retained_admissions).
6. If lag_days > 28: seasonal median of rows within ±14 days of
   target_end_date - 364 days; if none, closest single row.
7. Clamp to [0, inf]; if nonfinite, write 0.0.

Applicability: The short-lag branch uses the same-week-last-year value
scaled by the ratio of this year's most recent observation to last year's
same-period observation. This captures seasonal acceleration (e.g., rising
flu season) that pure persistence would miss, while adjusting for
year-to-year intensity differences.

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


def find_closest(df, target_date, max_days=14):
    """Find the admissions value of the row in df closest to target_date
    within max_days. Returns None if no row falls in the window."""
    diffs = (df["date"] - target_date).abs()
    mask = diffs <= pd.Timedelta(days=max_days)
    in_window = df[mask]
    if len(in_window) == 0:
        return None
    idx = in_window["date"].sub(target_date).abs().idxmin()
    return float(in_window.loc[idx, "admissions"])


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
    last_admissions = float(df["admissions"].iloc[-1])
    lag_days = (target_end_date - last_date).days

    if lag_days <= 28:
        # Short-lag branch: seasonal ratio scaling
        target_ly = target_end_date - pd.Timedelta(days=364)
        recent_ly_date = last_date - pd.Timedelta(days=364)

        ly_target = find_closest(df, target_ly, max_days=14)
        ly_recent = find_closest(df, recent_ly_date, max_days=14)

        if (
            ly_target is not None
            and ly_recent is not None
            and ly_recent > 0
            and np.isfinite(ly_target)
            and np.isfinite(ly_recent)
        ):
            ratio = last_admissions / ly_recent
            pred = ly_target * ratio
        else:
            # Fallback: pure persistence
            pred = last_admissions
    else:
        # Long-lag branch: seasonal median (same as parent)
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