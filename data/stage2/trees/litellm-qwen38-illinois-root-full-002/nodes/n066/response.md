

```python
"""
Seasonal Ratio (Multiplicative Seasonal Scaling) for weekly Illinois influenza hospital admissions.

Mechanism:
1. Read task.json for target_end_date; read history.csv, sort by date.
2. Compute last_obs = last row's admissions; last_obs_date = last row's date.
3. Compute target_analogue_date = target_end_date - 365 days. Find the row in history
   with date closest to target_analogue_date within 42 days; call its value A_target.
   If no row within 42 days, A_target = last_obs.
4. Compute last_obs_analogue_date = last_obs_date - 365 days. Find the row in history
   with date closest to last_obs_analogue_date within 42 days; call its value A_last.
   If no row within 42 days, A_last = last_obs.
5. If A_last > 0: ratio = last_obs / A_last; prediction = ratio * A_target.
6. Fallback (A_last <= 0): prediction = 0.8 * last_obs + 0.2 * A_target.
7. Clamp: prediction = max(0.0, prediction). Ensure finite.
8. Write {"prediction": prediction} to ./working/prediction.json.

Rationale: The ratio of the last observation to its last-year counterpart captures
this year's relative intensity. Applying that ratio to the target's last-year value
projects current intensity along the seasonal curve. This adapts the seasonal
adjustment to the actual trajectory rather than using a fixed weight, which should
outperform the parent's fixed 80/20 additive blend when there is meaningful
seasonal movement between the last observation date and the target date.

Control check (sample n066):
  last_obs=34 (2024-11-09), target_end=2024-11-23
  target_analogue=2023-11-23 -> closest 2023-11-25 (2 days) -> A_target=102
  last_obs_analogue=2023-11-09 -> closest 2023-11-11 (2 days) -> A_last=54
  ratio=34/54, prediction=34/54*102≈64.2  (matches expected)
"""

import json
import os

import numpy as np
import pandas as pd


def find_analogue(df, target_date, max_days=42):
    """Find the row in df with date closest to target_date within max_days.
    Returns the admissions value as float, or None if no row within max_days."""
    date_diffs = (df["date"] - target_date).abs()
    idx = date_diffs.idxmin()
    min_diff_days = date_diffs.iloc[idx].days
    if min_diff_days <= max_days:
        return float(df["admissions"].iloc[idx])
    return None


def main():
    # Step 1: Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Step 2: Last observation
    last_obs = float(df["admissions"].iloc[-1])
    last_obs_date = df["date"].iloc[-1]

    # Step 3: Target analogue
    target_analogue_date = target_end_date - pd.Timedelta(days=365)
    A_target = find_analogue(df, target_analogue_date)
    if A_target is None:
        A_target = last_obs

    # Step 4: Last observation analogue
    last_obs_analogue_date = last_obs_date - pd.Timedelta(days=365)
    A_last = find_analogue(df, last_obs_analogue_date)
    if A_last is None:
        A_last = last_obs

    # Step 5-6: Compute prediction
    if A_last > 0:
        ratio = last_obs / A_last
        prediction = ratio * A_target
    else:
        # Fallback: parent's additive blend
        prediction = 0.8 * last_obs + 0.2 * A_target

    # Step 7: Clamp and ensure finite
    prediction = max(0.0, prediction)
    if not np.isfinite(prediction):
        prediction = 0.0

    # Step 8: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```