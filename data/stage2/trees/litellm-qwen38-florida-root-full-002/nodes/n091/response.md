

```python
"""
Seasonal-ratio scaling for short-gap origins with damped 364-day analogue for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv sorted by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap > 28: use the parent's long-gap logic (0.5*analogue + 0.5*last_obs) unchanged.
4. If gap <= 28 (short-gap branch):
   a) For each of the last 4 observations (date_i, value_i), find the history row closest to
      (date_i - 364 days) within ±7 days; call its value A_i.
   b) For each pair where A_i > 0, compute ratio_i = value_i / A_i.
   c) If at least 2 ratios are available: R = median of ratios.
   d) Find the 364-day analogue A_target for target_end_date (closest row within ±7 days).
   e) If A_target found: prediction = R * A_target.
   f) Fallback: if fewer than 2 ratios or A_target not found, use the parent's damped trend
      (last 4 obs, OLS slope, 0.5 damping).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.
Fallback for empty history: output 0.0.

This replaces the parent's damped trend on the short-gap case with a seasonal-ratio approach
that anchors the forecast to the 364-day seasonal level while adjusting for year-over-year
intensity changes. The ratio captures how this season's recent actuals compare to their own
364-day analogues, providing a data-driven adjustment factor that preserves seasonal structure
while adapting to the current season's relative intensity.
"""

import json
import math
import os
import numpy as np
import pandas as pd


def find_analogue(df, target_date, tol_days=7):
    """Find the history row closest to target_date within tol_days.
    Returns the admissions value or None if no row is within tolerance."""
    date_diff = (df["date"] - target_date).abs()
    min_diff_idx = date_diff.idxmin()
    min_diff = date_diff.loc[min_diff_idx]
    if min_diff <= pd.Timedelta(days=tol_days):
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

    if gap > 28:
        # Long-gap branch: damped 364-day analogue (parent logic unchanged)
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = find_analogue(df, analogue_date)
        if A is not None:
            prediction = 0.5 * A + 0.5 * last_obs_value
        else:
            prediction = last_obs_value
    else:
        # Short-gap branch: seasonal-ratio scaling
        n = min(4, len(df))
        recent = df.iloc[-n:]

        # Compute ratios for each of the last n observations
        ratios = []
        for i in range(len(recent)):
            date_i = recent["date"].iloc[i]
            value_i = float(recent["admissions"].iloc[i])
            analogue_date_i = date_i - pd.Timedelta(days=364)
            A_i = find_analogue(df, analogue_date_i)
            if A_i is not None and A_i > 0:
                ratios.append(value_i / A_i)

        # Find the 364-day analogue for target_end_date
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A_target = find_analogue(df, target_analogue_date)

        if len(ratios) >= 2 and A_target is not None:
            R = float(np.median(ratios))
            prediction = R * A_target
        else:
            # Fallback: damped trend (parent logic)
            recent_vals = df["admissions"].iloc[-n:].values.astype(float)
            if n >= 3:
                x = np.arange(n, dtype=float)
                y = recent_vals
                slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum(
                    (x - x.mean()) ** 2
                )
                prediction = last_obs_value + 0.5 * slope
            else:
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