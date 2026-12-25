

```python
#!/usr/bin/env python3
"""
Short-lag seasonally scaled persistence for weekly California influenza
hospital admissions.

Mechanism:
- Short-lag (gap_days <= 28): Compute the prior-year seasonal ratio by
  finding the nearest history row to (target_end_date - 364 days) and
  (last_date - 364 days), each within a +/-14 day window. The ratio
  r = prior_target / prior_last captures the seasonal ramp from the
  last-observed week to the target week in the prior year. The forecast
  is last_val * (0.5 + 0.5 * r), which damps the seasonal adjustment
  toward the current level. If prior_last is zero/missing but
  prior_target exists, use a blend 0.75*last_val + 0.25*prior_target.
  If no prior-year rows exist, fall back to last_val.
- Long-lag (gap_days > 28): Nearest prior-year analogue (target_end_date
  - 364 days) within +/-14 days, ties to earlier date. Fallback to
  median of last 4 observations, then last observation, then 0.

This addresses the parent's weakness of repeating the last observation
unchanged during seasonal ramps (e.g., fall/winter flu onset) by
incorporating the prior year's week-over-week change at the same
seasonal position.

Check trace (short_lag case):
  last_date=2024-11-09, last_val=142, target_end_date=2024-11-23
  gap=14 -> short branch
  target_analogue=2023-11-25 -> nearest row: 2023-11-25, admissions=459
  last_analogue=2023-11-11 -> nearest row: 2023-11-11, admissions=231
  r = 459/231 = 1.9870, clipped to [0.5, 2.0] -> 1.9870
  forecast = 142 * (0.5 + 0.5*1.9870) = 142 * 1.4935 = 212.08
"""

import json
import os
import numpy as np
import pandas as pd


def find_nearest_row(df, target_date, window_days=14):
    """Find the row in df closest to target_date within window_days.
    Ties broken by earlier date. Returns (date, admissions) or (None, None)."""
    date_diffs = (df["date"] - target_date).abs()
    mask = date_diffs <= pd.Timedelta(days=window_days)
    selected = df.loc[mask].copy()
    if len(selected) == 0:
        return None, None
    selected["diff"] = (selected["date"] - target_date).abs()
    selected = selected.sort_values(["diff", "date"]).reset_index(drop=True)
    return selected["date"].iloc[0], float(selected["admissions"].iloc[0])


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    issue_date = task.get("issue_date")

    # Coerce admissions to float and drop nonfinite
    df["admissions"] = pd.to_numeric(df["admissions"], errors="coerce")
    df = df.dropna(subset=["admissions"]).reset_index(drop=True)

    # Keep rows with date <= issue_date when issue_date is present
    if issue_date is not None:
        issue_ts = pd.Timestamp(issue_date)
        df = df[df["date"] <= issue_ts].reset_index(drop=True)

    # If no valid rows remain
    if len(df) == 0:
        forecast = 0.0
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": forecast}, f)
        return

    last_date = df["date"].iloc[-1]
    last_val = float(df["admissions"].iloc[-1])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: seasonally scaled persistence
        target_analogue = target_end_date - pd.Timedelta(days=364)
        last_analogue = last_date - pd.Timedelta(days=364)

        _, prior_target = find_nearest_row(df, target_analogue, window_days=14)
        _, prior_last = find_nearest_row(df, last_analogue, window_days=14)

        if prior_last is not None and prior_last > 1e-9 and prior_target is not None:
            r = prior_target / prior_last
            r = np.clip(r, 0.5, 2.0)
            forecast = last_val * (0.5 + 0.5 * r)
        elif prior_target is not None:
            # prior_last is missing or zero, but prior_target available
            forecast = 0.75 * last_val + 0.25 * prior_target
        else:
            # No prior-year row available
            forecast = last_val
    else:
        # Long-lag: nearest prior-year analogue (parent behavior)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask].copy()

        if len(selected) >= 1:
            selected["diff"] = (selected["date"] - analogue_date).abs()
            selected = selected.sort_values(["diff", "date"]).reset_index(drop=True)
            forecast = float(selected["admissions"].iloc[0])
        else:
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_val

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_val)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```