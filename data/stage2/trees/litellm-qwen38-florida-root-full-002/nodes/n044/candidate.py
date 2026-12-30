"""
Damped trend extrapolation for short-gap origins with damped 364-day analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch):
   a) Take the last min(4, len(df)) observations.
   b) If count >= 3: fit OLS slope (x=0..n-1, y=values). prediction = last_obs + 0.5 * slope.
   c) If count < 3: prediction = last_obs (persistence fallback).
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days.
   b) Find the history row closest to analogue_date within ±7 days; call its value A.
   c) If found: prediction = 0.5 * A + 0.5 * last_obs_value.
   d) Fallback if no row within ±7 days: use persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

This extends the parent's persistence-based short-gap branch with a damped linear trend
that captures short-term momentum (seasonal ramp-up or decline) while remaining conservative
via the 0.5 damping factor on the slope. The long-gap branch retains the parent's damped
364-day analogue logic.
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
        # Long-gap branch: damped 364-day analogue (parent logic)
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Find the row closest to analogue_date within ±7 days
        date_diff = (df["date"] - analogue_date).abs()
        min_diff_idx = date_diff.idxmin()
        min_diff = date_diff.loc[min_diff_idx]

        if min_diff <= pd.Timedelta(days=7):
            A = float(df["admissions"].loc[min_diff_idx])
            prediction = 0.5 * A + 0.5 * last_obs_value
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
