

```python
"""
Damped recent trend for short lag; unscaled 364-day analogue for long lag.

Mechanism:
- Short-lag (lag_days <= 60): prediction = last_val + 0.5 * max(0, last_val - prev_val).
  This captures seasonal onset (positive week-over-week change) while damping noise.
  If only one row exists, use that value. If no rows, prediction = 0.
- Long-lag (lag_days > 60): Find the closest observation to target_end_date - 364 days
  within 28 days. This directly estimates the target week's seasonal level without
  peak-ratio distortion.
  Fallbacks: median admissions in target month of previous year, then median of all
  admissions, then 0.

Deviation from direction: None. The implementation follows the direction exactly.

Control check:
- issue_date: 2024-11-13, target_end_date: 2024-11-23
- Last two rows: 2024-11-02 (15), 2024-11-09 (55)
- lag_days = (2024-11-23 - 2024-11-09).days = 14 <= 60
- prediction = 55 + 0.5 * max(0, 55 - 15) = 55 + 20 = 75
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read task metadata
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.to_datetime(task["target_end_date"])

    # Read history
    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    dates = df["date"]
    values = df["admissions"].values.astype(float)

    if len(df) == 0:
        forecast = 0.0
    else:
        last_date = dates.iloc[-1]
        last_val = float(values[-1])
        lag_days = (target_end_date - last_date).days

        if lag_days <= 60:
            # SHORT-LAG: damped recent trend
            if len(df) >= 2:
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: 364-day analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Find closest row within 28 days of anchor
            mask = date_diff <= pd.Timedelta(days=28)
            if mask.any():
                candidates = df[mask].copy()
                candidates["diff"] = (candidates["date"] - anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                forecast = float(df.loc[closest_idx, "admissions"])

            # Fallback: median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Fallback: 0
            if forecast is None:
                forecast = 0.0

    # Clamp to nonnegative and ensure finite
    forecast = float(forecast)
    if not np.isfinite(forecast):
        forecast = 0.0
    forecast = max(0.0, forecast)

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```