

```python
"""
Gap-adaptive weight on annual analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch): use seasonal ratio (last_obs * A / B),
   where A is the value closest to target_end_date - 364d and B is the value
   closest to last_obs_date - 364d. Fallback to persistence if A or B missing
   or B == 0.
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days. Find A via
      find_closest_value (±7 days).
   b) Compute weight w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0).
   c) If A found: prediction = w * A + (1 - w) * last_obs_value.
   d) Fallback if A not found: persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Rationale: When the gap between last observation and target exceeds ~100 days,
the last observation is from a different season (e.g., April spring values vs
November peak) and is a poor level predictor. Increasing the weight on the
364-day analogue (same season as target) from 0.5 toward 0.9 as gap grows
anchors the forecast to the seasonally-relevant level.

Control check: gap=203, w=min(0.9, 0.5+0.4*175/100)=0.9,
prediction=0.9*652+0.1*266=613.4.
"""

import json
import math
import os
import pandas as pd


def find_closest_value(df, target_date, max_days=7):
    """Find the admissions value from the row closest to target_date within max_days."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=max_days):
        return float(df["admissions"].loc[min_diff_idx])
    return None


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
        # Short-gap branch: seasonal ratio
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            prediction = last_obs_value * (A / B)
        else:
            # Fallback: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: gap-adaptive weight on annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_closest_value(df, analogue_date)

        if A is not None:
            # Weight increases from 0.5 at gap=28 to 0.9 at gap>=128
            w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0)
            prediction = w * A + (1 - w) * last_obs_value
        else:
            # Fallback: persistence
            prediction = last_obs_value

    # Ensure finite and nonnegative
    if not math.isfinite(prediction):
        prediction = float(df["admissions"].mean())
    prediction = max(0.0, prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```