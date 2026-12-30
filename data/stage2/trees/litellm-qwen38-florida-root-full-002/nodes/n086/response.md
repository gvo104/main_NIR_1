

```python
"""
Local window average analogue for seasonal ratio forecasting.

Mechanism:
1. Read task.json for target_end_date; read history.csv and sort by date.
2. Compute gap = (target_end_date - last_obs_date).days.
3. If gap <= 28 (short-gap branch): use seasonal ratio (last_obs * A / B),
   where A is the local window average around target_end_date - 364d and B is
   the local window average around last_obs_date - 364d. Fallback to persistence
   if A or B missing or B == 0.
4. If gap > 28 (long-gap branch):
   a) Compute analogue_date = target_end_date - 364 days. Find A via
      local_window_average (±14 days, expand to ±21 if no points found).
   b) Compute weight w = min(0.9, 0.5 + 0.4 * (gap - 28) / 100.0).
   c) If A found: prediction = w * A + (1 - w) * last_obs_value.
   d) Fallback if A not found: persistence (last_obs_value).
5. Clamp to nonnegative, ensure finite. Write to ./working/prediction.json.

Key deviation from parent: Replaced find_closest_value (single point within ±7 days)
with local_window_average (mean of all points within ±14 days of the analogue date,
expanding to ±21 days if no points found in the initial window). This reduces
week-to-week noise in the seasonal reference level, particularly when the single
closest point is an outlier relative to neighboring weeks. In the control case,
the window around 2023-11-23 captures both 2023-11-25 (701) and 2023-11-11 (462),
producing a smoothed A strictly between those values rather than picking just one.
"""

import json
import math
import os
import pandas as pd


def local_window_average(df, target_date, max_days=14):
    """
    Return the mean admissions of all rows within max_days of target_date.
    If no rows fall within max_days, expand the window to max_days + 7 days.
    If still no rows, return None.
    """
    date_diff = (df["date"] - target_date).abs()
    mask = date_diff <= pd.Timedelta(days=max_days)
    if mask.any():
        return float(df["admissions"].loc[mask].mean())
    # Expand window by 7 days
    mask_expanded = date_diff <= pd.Timedelta(days=max_days + 7)
    if mask_expanded.any():
        return float(df["admissions"].loc[mask_expanded].mean())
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
        # Short-gap branch: seasonal ratio with local window averages
        target_analogue_date = target_end_date - pd.Timedelta(days=364)
        lastobs_analogue_date = last_obs_date - pd.Timedelta(days=364)

        A = local_window_average(df, target_analogue_date)
        B = local_window_average(df, lastobs_analogue_date)

        if A is not None and B is not None and B > 0:
            prediction = last_obs_value * (A / B)
        else:
            # Fallback: persistence
            prediction = last_obs_value
    else:
        # Long-gap branch: gap-adaptive weight on annual analogue
        analogue_date = target_end_date - pd.Timedelta(days=364)
        A = local_window_average(df, analogue_date)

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