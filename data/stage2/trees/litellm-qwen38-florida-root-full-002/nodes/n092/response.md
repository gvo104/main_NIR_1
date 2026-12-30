

```python
"""
Additive blend of 364-day analogue and persistence for weekly Florida influenza
hospital admissions forecasting.

Mechanism:
1. Read task.json for target_end_date; read history.csv, parse dates, sort by date.
2. If history is empty, write 0.0.
3. Compute gap = (target_end_date - last_obs_date).days.
4. If gap <= 28: prediction = last_obs_value (persistence).
5. If gap > 28: find A = value in history closest to (target_end_date - 364 days)
   within ±7 days.
   - If A found: prediction = 0.5 * A + 0.5 * last_obs_value.
   - If A not found: prediction = last_obs_value (persistence fallback).
6. Clamp to [0, inf], ensure finite. Write to ./working/prediction.json.

This replaces the parent's damped multiplicative ratio (which amplified single-point
noise in the last observation) with a simple additive blend. The rationale is that
the ratio mechanism (e.g., 266/137 = 1.94) produces a damped factor of 1.28 that
overshoots the true value on long-gap origins. The additive 50/50 blend is more
robust to single-point noise and achieved lower MAE (405.94) in the ancestor path.

Check verification (long_lag case):
  target_end_date = 2024-11-16, last_obs = 266 at 2024-04-27
  gap = 203 > 28
  target_analogue_date = 2024-11-16 - 364d = 2023-11-18
  A = 652 (value at 2023-11-18)
  prediction = 0.5*652 + 0.5*266 = 326 + 133 = 459.0  ✓
"""

import json
import math
import os
import pandas as pd


def find_analogue(df, target_date, tol_days=7):
    """Find the value in df closest to target_date within tol_days. Returns (value, found)."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
        return float(df["admissions"].loc[min_diff_idx]), True
    return None, False


def main():
    # Read task.json
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])

    # If history is empty, output 0.0
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    # Sort by date to ensure last row is the most recent
    df = df.sort_values("date").reset_index(drop=True)

    last_obs_date = df["date"].iloc[-1]
    last_obs_value = float(df["admissions"].iloc[-1])
    gap = (target_end_date - last_obs_date).days

    if gap <= 28:
        # Short-gap branch: persistence
        prediction = last_obs_value
    else:
        # Long-gap branch: additive blend of 364-day analogue and persistence
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, A_found = find_analogue(df, target_analogue_date, tol_days=7)

        if A_found:
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # A not found: persistence fallback
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = last_obs_value
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```