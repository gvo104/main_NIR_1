

```python
"""
Damped seasonal ratio for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap > 28 (long-gap branch):
   a) Find the history row closest to (target_end_date - 364 days) within ±7 days; call its value A.
   b) Find the history row closest to (last_obs_date - 364 days) within ±7 days; call its value B.
   c) If both A and B found and B > 0:
      ratio = last_obs / B
      damped = 1 + 0.3 * (ratio - 1)
      prediction = A * damped
   d) If B not found or B == 0: fallback to parent blend (0.5*A + 0.5*last_obs).
   e) If A not found: persistence (last_obs).
4. If gap <= 28 (short-gap branch): persistence (last observation value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: 0.0.

The key insight over the parent (which used a fixed 50/50 additive blend) is that
the multiplicative ratio of current-season level to last-year level at the last
observation point captures year-to-year severity differences more accurately.
When the current season is much stronger (e.g., ratio ~1.94), the damped ratio
scales the target's analogue proportionally rather than averaging additively.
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
        # Long-gap branch: damped seasonal ratio
        # Find target's 364-day analogue (A)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, A_found = find_analogue(df, target_analogue_date, tol_days=7)

        if not A_found:
            # A not found: persistence
            prediction = last_obs_value
        else:
            # Find last_obs's 364-day analogue (B)
            last_obs_analogue_date = last_obs_date - pd.Timedelta(days=364)
            B, B_found = find_analogue(df, last_obs_analogue_date, tol_days=7)

            if B_found and B > 0:
                # Compute damped seasonal ratio
                ratio = last_obs_value / B
                damped = 1.0 + 0.3 * (ratio - 1.0)
                prediction = A * damped
            else:
                # B not found or B == 0: fallback to parent blend
                prediction = 0.5 * A + 0.5 * last_obs_value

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