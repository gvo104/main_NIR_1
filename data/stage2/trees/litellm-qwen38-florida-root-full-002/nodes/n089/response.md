

```python
"""
Multi-year seasonal average for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch, unchanged from parent):
   a) target_analogue_date = target_end_date - 364 days; find A (±7 days).
   b) lastobs_analogue_date = last_obs_date - 364 days; find B (±7 days).
   c) If A and B found and B > 0: ratio_pred = last_obs_value * (A / B);
      prediction = 0.7 * ratio_pred + 0.3 * A.
   d) Fallback if B not found or B == 0: prediction = 0.5 * A + 0.5 * last_obs_value
      (if A found), else persistence.
   e) Fallback if A not found: prediction = last_obs_value.
4. If gap > 28 (long-gap branch, NEW multi-year seasonal average):
   a) target_analogue_date = target_end_date - 364 days.
   b) For k = 0, 1, 2, ...: compute analogue_k = target_analogue_date - 364*k days.
      Find the closest row within ±7 days of analogue_k. Collect the value.
      Stop when analogue_k is before the earliest date in history (minus 7 days).
   c) If 2+ values found: prediction = mean of those values.
   d) If exactly 1 value found: prediction = 0.7 * A + 0.3 * last_obs_value.
   e) If 0 values found: prediction = last_obs_value (persistence).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Rationale: For long-gap origins, the last observation is from a different season
(e.g., April spring vs November fall target). The parent blends 0.5*analogue +
0.5*last_obs, injecting out-of-season noise. A multi-year average of the same
calendar position across all available years is a more robust seasonal estimate.

Check trace (long_lag case):
- target_end_date = 2024-11-16, last_obs_date = 2024-04-27, gap = 203 > 28.
- target_analogue_date = 2023-11-18.
- k=0: closest to 2023-11-18 → 2023-11-18 (652).
- k=1: closest to 2022-11-20 → should find a row in 2022-11-13..2022-11-27.
- k=2: 2021-11-22 is before history start (2022-10-01), so stop.
- 2 values found → prediction = mean(652, value_2022).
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
        # Short-gap branch: blended seasonal ratio (unchanged from parent)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = find_closest_value(df, target_analogue_date)
        B = find_closest_value(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            ratio_pred = last_obs_value * (A / B)
            prediction = 0.7 * ratio_pred + 0.3 * A
        elif A is not None:
            # B not found or B == 0: blend analogue with persistence
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            # A not found: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: multi-year seasonal average
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        earliest_date = df["date"].iloc[0]

        values = []
        for k in range(10):  # up to 10 years back
            analogue_k = target_analogue_date - pd.Timedelta(days=364 * k)
            # Stop if we've gone before the earliest date in history
            if analogue_k < earliest_date - pd.Timedelta(days=7):
                break
            val = find_closest_value(df, analogue_k)
            if val is not None:
                values.append(val)

        if len(values) >= 2:
            prediction = sum(values) / len(values)
        elif len(values) == 1:
            prediction = 0.7 * values[0] + 0.3 * last_obs_value
        else:
            # No analogue found: persistence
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