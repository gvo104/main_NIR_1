```python
"""
Multi-week seasonal average for one-week-ahead forecasting of weekly US influenza hospital admissions.

Mechanism:
  1. Read history.csv and task.json. Parse target_end_date.
  2. Compute lag_days = (target_end_date - last_date).days.
  3. Compute t52 = target_end_date - 364 days.
  4. Find ALL observations within ±14 days of t52 (window = [t52 - 14d, t52 + 14d]). Let this set be S.
  5. If S is non-empty: y52 = mean(values in S).
     Then compute l52 = last_date - 364d, find all observations within ±14 days of l52, let set be L.
     If L is non-empty and mean(L) > 0: scale = clip(last_val / mean(L), 0.5, 2.0); pred = y52 * scale.
     Else: pred = y52.
  6. If S is empty: pred = last_val (persistence fallback).
  7. Clamp to max(0, pred). Write to ./working/prediction.json.

Rationale: A single week's observation is noisy; averaging all observations within a ±14-day
window around the same-season date reduces variance and should improve MAE across all 35 origins
by smoothing out week-to-week fluctuations in the seasonal reference.

Deviation from parent: The parent used a single nearest observation (with different window sizes
for short vs long lead: 14 days for short, 21 days for long). This implementation uses the mean
of ALL observations within a uniform ±14-day window for both the seasonal reference and the
scaling reference, eliminating the branch distinction and reducing sensitivity to which specific
week is selected. The logic is the same regardless of lag_days.
"""

import json
import os
import math
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Handle empty history
    if len(df) == 0:
        os.makedirs("./working", exist_ok=True)
        with open("./working/prediction.json", "w") as f:
            json.dump({"prediction": 0.0}, f)
        return

    dates = pd.DatetimeIndex(df["date"].values)
    values = df["admissions"].values.astype(float)
    n = len(values)

    last_date = dates[-1]
    last_val = values[-1]

    # Compute lag_days
    lag_days = (target_end_date - last_date).days

    # Compute t52 = target_end_date - 364 days
    t52 = target_end_date - pd.Timedelta(days=364)

    # Find ALL observations within ±14 days of t52
    window_start = t52 - pd.Timedelta(days=14)
    window_end = t52 + pd.Timedelta(days=14)

    mask_s = (dates >= window_start) & (dates <= window_end)
    S = values[mask_s]

    if len(S) > 0:
        y52 = float(np.mean(S))

        # Compute l52 = last_date - 364 days
        l52 = last_date - pd.Timedelta(days=364)
        l_window_start = l52 - pd.Timedelta(days=14)
        l_window_end = l52 + pd.Timedelta(days=14)

        mask_l = (dates >= l_window_start) & (dates <= l_window_end)
        L = values[mask_l]

        if len(L) > 0:
            mean_L = float(np.mean(L))
            if mean_L > 0:
                scale = last_val / mean_L
                scale = max(0.5, min(2.0, scale))
                prediction = y52 * scale
            else:
                prediction = y52
        else:
            prediction = y52
    else:
        # Fallback to persistence if no seasonal reference available
        prediction = last_val

    # Clamp to non-negative finite value
    if prediction is None or not math.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    prediction = float(prediction)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```