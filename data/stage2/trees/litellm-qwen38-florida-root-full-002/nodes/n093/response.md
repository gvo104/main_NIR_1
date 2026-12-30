

```python
"""
Capped multi-point seasonal ratio for long-gap origins.

Mechanism:
1. Read task.json for target_end_date; read history.csv, parse dates, sort by date.
2. If history empty, write 0.0.
3. Compute gap = (target_end_date - last_obs_date).days.
4. If gap <= 28: prediction = last_obs_value (persistence).
5. If gap > 28:
   a) Find A = value closest to (target_end_date - 364 days) within ±7 days.
      If A not found: prediction = last_obs_value.
   b) Take the last min(4, len(df)) observations.
      For each observation obs_i at date d_i, find B_i = value closest to
      (d_i - 364 days) within ±7 days.
      Collect ratios r_i = obs_i / B_i for all valid pairs where B_i > 0.
   c) If at least 1 valid ratio:
      mean_ratio = mean of valid ratios
      damped = clip(1 + 0.3*(mean_ratio - 1), 0.7, 1.4)
      prediction = A * damped
   d) If 0 valid ratios: prediction = 0.5*A + 0.5*last_obs_value.
6. Clamp to [0, inf], ensure finite. Write to ./working/prediction.json.

The key improvement over the parent (single-point ratio) is averaging the ratio
over the last 4 observations to reduce noise in the year-to-year severity estimate,
and capping the damped multiplier to [0.7, 1.4] to prevent extreme extrapolation.
This preserves the ratio's directional signal (current season stronger/weaker than
last year) while bounding the maximum per-origin error.
"""

import json
import math
import os
import pandas as pd


def find_analogue(df, target_date, tol_days=7):
    """Find the value in df closest to target_date within tol_days.

    Returns (value, found) where found is True if a row within tol_days exists.
    """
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
        # Long-gap branch: capped multi-point seasonal ratio
        # Find target's 364-day analogue (A)
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        A, A_found = find_analogue(df, target_analogue_date, tol_days=7)

        if not A_found:
            # A not found: persistence fallback
            prediction = last_obs_value
        else:
            # Take the last min(4, len(df)) observations
            n_obs = min(4, len(df))
            recent = df.iloc[-n_obs:]

            # For each recent observation, find its 364-day analogue and compute ratio
            ratios = []
            for _, row in recent.iterrows():
                d_i = row["date"]
                obs_i = float(row["admissions"])
                analogue_date = d_i - pd.Timedelta(days=364)
                B_i, B_found = find_analogue(df, analogue_date, tol_days=7)
                if B_found and B_i > 0:
                    ratios.append(obs_i / B_i)

            if len(ratios) >= 1:
                # Use mean of available ratios (1 or more)
                mean_ratio = sum(ratios) / len(ratios)
                damped = 1.0 + 0.3 * (mean_ratio - 1.0)
                # Cap the damped multiplier to [0.7, 1.4]
                damped = max(0.7, min(1.4, damped))
                prediction = A * damped
            else:
                # 0 valid ratios: fallback blend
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