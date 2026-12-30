

```python
#!/usr/bin/env python3
"""
Windowed multi-point seasonal ratio for weekly Texas influenza hospital
admissions forecasting.

Mechanism:
- Compute target_ref = target_end_date - 365 days (try 364, 366 if no rows
  within ±14 days of that date).
- Compute recent_ref = last_date - 365 days (try 364, 366 similarly).
- target_window = all history rows within ±14 days of target_ref.
- recent_window = all history rows within ±14 days of recent_ref.
- target_value = mean(target_window.admissions) if non-empty, else 28-day
  median fallback around target_end_date - 365.
- ratio = latest_admission / mean(recent_window.admissions), clipped to
  [0.1, 5.0]; if recent_window is empty or mean is 0, ratio = 1.0.
- prediction = max(0, target_value * ratio).

Applicability:
- Works for both short-lag and long-lag forecast origins.
- Averaging over a ±14-day window around each anchor date reduces sensitivity
  to single-week anomalies and produces a more robust seasonal level estimate,
  particularly when the seasonal peak is broad (as in Texas influenza where
  admissions span multiple weeks near the peak).

No material deviations from the plan.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Filter to rows <= target_end_date (safety; dates should already comply)
    df = df[df["date"] <= target_end_date].reset_index(drop=True)

    if df.empty:
        prediction = 0.0
    else:
        last_date = df["date"].iloc[-1]
        latest_admission = float(df["admissions"].iloc[-1])

        # Step 3: Find target_ref by trying offsets 365, 364, 366
        # Use the first offset that yields a non-empty ±14-day window
        target_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = target_end_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                target_window = window
                break

        # Step 3 (continued): Find recent_ref by trying offsets 365, 364, 366
        recent_window = pd.DataFrame()
        for offset in (365, 364, 366):
            candidate = last_date - pd.Timedelta(days=offset)
            window = df[
                (df["date"] >= candidate - pd.Timedelta(days=14))
                & (df["date"] <= candidate + pd.Timedelta(days=14))
            ]
            if not window.empty:
                recent_window = window
                break

        # Step 5 & 9: Determine target_value
        if not target_window.empty:
            target_value = float(target_window["admissions"].mean())
        else:
            # Fallback: 28-day median around target_end_date - 365
            ref_date = target_end_date - pd.Timedelta(days=365)
            fallback_window = df[
                (df["date"] >= ref_date - pd.Timedelta(days=28))
                & (df["date"] <= ref_date + pd.Timedelta(days=28))
            ]
            if not fallback_window.empty:
                target_value = float(fallback_window["admissions"].median())
            else:
                target_value = float(df["admissions"].median())

        # Steps 6 & 7: Compute ratio
        if not recent_window.empty:
            recent_mean = float(recent_window["admissions"].mean())
            if recent_mean > 0:
                ratio = latest_admission / recent_mean
                ratio = float(np.clip(ratio, 0.1, 5.0))
            else:
                ratio = 1.0
        else:
            ratio = 1.0

        # Step 8: Compute prediction
        prediction = target_value * ratio

        # Step 10: Clip to nonnegative
        prediction = max(0.0, float(prediction))

    # Step 11: Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```