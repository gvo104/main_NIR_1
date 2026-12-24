

```python
"""
Short-lag prior-year interval multiplier for weekly NY influenza hospital admissions.

Mechanism:
- Compute h = max(1, round((target_end_date - last_obs_date).days / 7)).
- If h <= 4 (short-lag):
    a) a_date = last_date - 364 days, b_date = target_end_date - 364 days.
    b) Find the row closest to a_date (value x) and closest to b_date (value y),
       treating as missing if the closest row is more than 21 days away.
       Tie on distance: choose the earliest date.
    c) If both exist and x > 0: m = y/x clipped to [0.5, 2.0]; forecast = last_val * m.
    d) Otherwise: forecast = last_val (persistence fallback).
- If h > 4 (long-lag):
    a) analogue_date = target_end_date - 364 days.
    b) Find the single row with minimum |date_i - analogue_date|.
    c) forecast = that row's admissions value. Fallback: last_val.
- Fallback: if history is empty, forecast = 0.
- Clip: forecast = max(0, forecast).

Rationale: For short horizons (h<=4), persistence discards the prior-year change
over the same short interval. Multiplying the last value by a clipped previous-year
ratio (target analogue / last analogue) captures the seasonal trend direction and
magnitude from the prior year, reducing MAE when the current season is following
a prior-year rise or fall (e.g., onset trend at 14-day leads).
"""

import json
import os
import numpy as np
import pandas as pd


def find_closest_row(history, target_date, max_days=21):
    """Find the row in history closest to target_date.

    Returns (value) as float, or None if no row within max_days.
    Tie on distance: choose the earliest date.
    """
    date_diffs = (history["date"] - target_date).abs()
    diff_days = date_diffs.dt.days

    min_diff = diff_days.min()
    if min_diff > max_days:
        return None

    # Get all rows with minimum distance
    mask = diff_days == min_diff
    candidates = history[mask]

    # Choose earliest date among ties
    earliest_idx = candidates["date"].idxmin()
    return float(history.loc[earliest_idx, "admissions"])


def main():
    # Read inputs
    with open("./input/task.json") as f:
        task = json.load(f)

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Fallback for empty history
    if len(history) == 0:
        forecast = 0.0
    else:
        last_obs_date = history["date"].iloc[-1]
        last_val = float(history["admissions"].iloc[-1])

        # Compute horizon in weeks
        h = round((target_end_date - last_obs_date).days / 7)
        h = max(h, 1)

        if h <= 4:
            # Short-lag: prior-year interval multiplier
            a_date = last_obs_date - pd.Timedelta(days=364)
            b_date = target_end_date - pd.Timedelta(days=364)

            x = find_closest_row(history, a_date, max_days=21)
            y = find_closest_row(history, b_date, max_days=21)

            if x is not None and y is not None and x > 0:
                m = y / x
                m = float(np.clip(m, 0.5, 2.0))
                forecast = last_val * m
            else:
                forecast = last_val
        else:
            # Long-lag: single-point annual analogue
            analogue_date = target_end_date - pd.Timedelta(days=364)

            date_diffs = (history["date"] - analogue_date).abs()
            diff_days = date_diffs.dt.days

            idx = diff_days.idxmin()
            forecast = float(history["admissions"].iloc[idx])

    forecast = max(0.0, float(forecast))

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```