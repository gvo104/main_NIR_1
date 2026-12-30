

```python
"""
Pure 364-day analogue for long-gap origins with damped trend for short-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) Take the last min(4, len(df)) observations.
   b) If count >= 3: fit OLS slope (x=0..n-1, y=values). prediction = last_obs + 0.5 * slope.
   c) If count < 3: prediction = last_obs (persistence fallback).
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days.
   b) Find all history rows within ±14 days of analogue_date.
   c) If one or more found: prediction = mean of their admissions values.
   d) If none found within ±14 days: widen to ±21 days.
   e) If still none: fallback to last_obs_value (persistence).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

Deviation from parent: The parent blended the 364-day analogue with the last observation
at 0.5 weight in the long-gap branch. This removes that blend and uses the pure 364-day
analogue (or ±1 week average around it) to avoid cross-season contamination when the last
observation is from a different influenza season (e.g., spring peak vs. fall/winter peak).
"""

import json
import math
import os
import numpy as np
import pandas as pd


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
        # Short-gap branch: damped linear trend
        n = min(4, len(df))
        recent = df["admissions"].iloc[-n:].values.astype(float)

        if n >= 3:
            x = np.arange(n, dtype=float)
            y = recent
            # OLS slope: slope = cov(x,y) / var(x)
            slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum(
                (x - x.mean()) ** 2
            )
            prediction = last_obs_value + 0.5 * slope
        else:
            # Persistence fallback for very short history
            prediction = last_obs_value
    else:
        # Long-gap branch: pure 364-day analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find all history rows within ±14 days of analogue_date
        date_diff = (df["date"] - analogue_date).abs()
        mask_14 = date_diff <= pd.Timedelta(days=14)
        candidates_14 = df.loc[mask_14, "admissions"].values

        if len(candidates_14) > 0:
            prediction = float(np.mean(candidates_14))
        else:
            # Widen to ±21 days
            mask_21 = date_diff <= pd.Timedelta(days=21)
            candidates_21 = df.loc[mask_21, "admissions"].values

            if len(candidates_21) > 0:
                prediction = float(np.mean(candidates_21))
            else:
                # Fallback: persistence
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