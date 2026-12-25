

```python
#!/usr/bin/env python3
"""
Long-lag nearest-neighbor seasonal match for forecasting weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the most recent observation as the forecast.
  Level persistence dominates at 1-2 week horizons.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Find the single history row whose date is closest to analogue_date (minimum
  absolute date difference). If that minimum difference is <= 28 days,
  forecast = that row's admissions. Otherwise, fall back to median of last
  4 observations, then single last if fewer than 4 rows.
- Clip to max(0, forecast). Ensure finite.

Rationale vs parent (±14-day median window, MAE 515.629):
The parent uses a median over all rows within ±14 days of the analogue date.
This can be pulled by asymmetric window contents (e.g., a rising edge with
multiple low values on one side). The nearest-neighbor approach selects the
single closest observation, which is a defensible central estimate without
being influenced by off-peak weeks that happen to fall within the window.
This is expected to improve accuracy on the 7 long-lag origins where the
target falls in peak season.

Control check trace:
- target_end_date = 2024-11-16, last_date = 2024-04-27, gap_days = 203 > 28
- analogue_date = 2024-11-16 - 364 days = 2023-11-18
- Row 2023-11-18 (admissions=360) has distance = 0 <= 14 days
- forecast = 360.0
- Result is finite and nonnegative.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Get last observation
    last_row = df.iloc[-1]
    last_date = last_row["date"]
    last_admissions = float(last_row["admissions"])

    gap_days = (target_end_date - last_date).days

    if gap_days <= 28:
        # Short-lag: level persistence
        forecast = last_admissions
    else:
        # Long-lag: nearest-neighbor seasonal match
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Compute absolute date difference for every row to analogue_date
        date_diffs = (df["date"] - analogue_date).abs()

        # Find the row with minimum absolute difference
        min_idx = date_diffs.idxmin()
        min_diff_days = date_diffs.loc[min_idx].days
        closest_admissions = float(df.loc[min_idx, "admissions"])

        if min_diff_days <= 28:
            # Use the single closest observation
            forecast = closest_admissions
        else:
            # No rows within 28 days of analogue: fall back
            n = len(df)
            if n >= 4:
                forecast = float(df["admissions"].iloc[-4:].median())
            else:
                forecast = last_admissions

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, last_admissions)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```