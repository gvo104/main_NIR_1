

```python
"""
Blend seasonal ratio with raw annual analogue for short-gap origins,
using a 2-week smoothed current level to reduce variance from noisy spikes.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) smoothed_level = mean of the last min(2, len(df)) admissions values.
   b) target_analogue_date = target_end_date - 364 days; find A (±7 days).
   c) lastobs_analogue_date = last_obs_date - 364 days; find B (±7 days).
   d) If A and B found and B > 0: ratio_pred = smoothed_level * (A / B);
      prediction = 0.7 * ratio_pred + 0.3 * A.
   e) Fallback if B not found or B == 0: prediction = 0.5 * A + 0.5 * smoothed_level
      (if A found), else smoothed_level.
   f) Fallback if A not found: prediction = smoothed_level.
4. If gap > 28 (long-gap branch):
   a) analogue_date = target_end_date - 364 days; find A (±7 days).
   b) If A found: prediction = 0.5 * A + 0.5 * last_obs_value.
   c) Fallback if A not found: use persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

Deviation from parent: The short-gap branch uses a 2-week smoothed level
instead of the raw last observation, reducing the impact of single-week spikes
on the ratio multiplier. This stabilizes predictions when the most recent week
is an outlier relative to the preceding week.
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
        # Short-gap branch: blended seasonal ratio with smoothed level
        # Use 2-week smoothed level to reduce spike sensitivity
        n_smooth = min(2, len(df))
        smoothed_level = float(df["admissions"].iloc[-n_smooth:].mean())

        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            ratio_pred = smoothed_level * (A / B)
            prediction = 0.7 * ratio_pred + 0.3 * A
        elif A is not None:
            # B not found or B == 0: blend analogue with smoothed level
            prediction = 0.5 * A + 0.5 * smoothed_level
        else:
            # A not found: use smoothed level
            prediction = smoothed_level
    else:
        # Long-gap branch: damped analogue (unchanged from parent)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_closest_value(df, analogue_date)

        if A is not None:
            prediction = 0.5 * A + 0.5 * last_obs_value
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