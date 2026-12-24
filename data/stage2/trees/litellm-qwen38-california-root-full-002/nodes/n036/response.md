

```python
#!/usr/bin/env python3
"""
Narrow robust long-lag seasonal median for forecasting weekly California
influenza hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the most recent observation as the forecast.
  Level persistence dominates at 1-2 week horizons.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 14 days.
  If at least one such row exists, forecast = median of their admissions.
  If no rows within ±14 days, widen to ±28 days and use median.
  If still none, fall back to median of last 4 observations, then single last.
- Clip to max(0, forecast). Ensure finite.

Rationale vs parent (±28-day mean, MAE 522.375):
The ancestor n007 used a ±14-day seasonal average with MAE 516.046, which is
lower than the parent's ±28-day mean. A narrower window with a robust central
tendency (median) should reduce sensitivity to off-peak or anomalous weeks
compared to the wider mean, especially on the seven long-lag origins where
the target is 161-203 days after the last observation.

Control check trace:
- target_end_date = 2024-11-16, last_date = 2024-04-27, gap_days = 203 > 28
- analogue_date = 2024-11-16 - 364 days = 2023-11-18
- Window ±14 days: [2023-11-04, 2023-12-02]
- Row 2023-11-18 (admissions=360) falls within the window
- forecast = median([360]) = 360.0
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
        # Long-lag: annual analogue with ±14-day median window
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Primary: ±14 days
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=14)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.median())
        else:
            # Fallback: widen to ±28 days
            mask_wide = date_diffs <= pd.Timedelta(days=28)
            selected_wide = df.loc[mask_wide, "admissions"]
            if len(selected_wide) >= 1:
                forecast = float(selected_wide.median())
            else:
                # Fallback: median of last 4 observations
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