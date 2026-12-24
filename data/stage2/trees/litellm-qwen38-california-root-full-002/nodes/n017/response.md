

```python
#!/usr/bin/env python3
"""
Long-lag ±28-day seasonal window for forecasting weekly California influenza
hospital admissions.

Mechanism:
- Short-lag (gap <= 28 days): use the most recent observation as the forecast.
  Level persistence dominates over seasonal change at 1-2 week horizons.
- Long-lag (gap > 28 days): compute analogue_date = target_end_date - 364 days.
  Select all history rows where abs(date - analogue_date) <= 28 days.
  If at least one such row exists, forecast = mean of their admissions.
  If no rows within ±28 days, fall back to median of last 4 observations,
  then single last observation.
- Clip to max(0, forecast). Ensure finite.

Deviation from parent (n007, ±14-day window, MAE 516.046): Widen the analogue
window from ±14 to ±28 days around the annual analogue date. The influenza
seasonal peak typically spans 4-6 weeks; a ±28-day window (approximately 8 weeks)
captures more of the peak duration, reducing sensitivity to the exact peak week
and producing a more stable long-lag forecast across the 7 long-lag origins
where peak timing can shift 1-2 weeks year to year.

Control check trace:
- target_end_date = 2024-11-16, last_date = 2024-04-27, gap_days = 203 > 28
- analogue_date = 2024-11-16 - 364 days = 2023-11-18
- Window: [2023-10-21, 2023-12-16]
- Row 2023-11-18 (admissions=360) falls within the window
- Forecast = mean of all rows in window (equals 360 if it is the only row)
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
        # Long-lag: annual analogue with ±28-day window
        analogue_date = target_end_date - pd.Timedelta(days=364)

        # Select all rows within ±28 days of analogue_date
        date_diffs = (df["date"] - analogue_date).abs()
        mask = date_diffs <= pd.Timedelta(days=28)
        selected = df.loc[mask, "admissions"]

        if len(selected) >= 1:
            forecast = float(selected.mean())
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