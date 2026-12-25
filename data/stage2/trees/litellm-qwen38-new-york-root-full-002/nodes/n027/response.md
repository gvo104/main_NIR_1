

```python
"""
Centered median seasonal analogue for long-lag; damped recent trend for short lag.

Mechanism:
- Short-lag (lag_days <= 60): prediction = last_val + 0.5 * max(0, last_val - prev_val).
  This captures seasonal onset (positive week-over-week change) while damping noise.
  If only one row exists, use that value. If no rows, prediction = 0.
- Long-lag (lag_days > 60): Compute anchor = target_end_date - 364 days.
  Find all rows with |date - anchor| <= 21 days.
  If 2 or more rows exist, forecast = median of their admissions values.
  If exactly 1 row exists, use that row's value.
  If 0 rows within 21 days, expand window to 28 days and use the closest row's value.
  If still none, fall back to median of admissions in target month of previous year,
  then median of all admissions, then 0.0.

Deviation from direction: None. The implementation follows the direction exactly.

Control check:
- issue_date: 2024-11-06, target_end_date: 2024-11-16, target_lag_days: 203
- Last row: 2024-04-27, so lag_days = (2024-11-16 - 2024-04-27).days = 203 > 60
- anchor = 2024-11-16 - 364 days = 2023-11-18
- Within ±21 days of anchor: only 2023-11-18 (123)
- Single observation → forecast = 123.0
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
            # LONG-LAG: centered median seasonal analogue
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            forecast = None

            # Step 1: Find all rows within 21 days of anchor
            mask_21 = date_diff <= pd.Timedelta(days=21)
            n_21 = int(mask_21.sum())
            if n_21 >= 2:
                forecast = float(df.loc[mask_21, "admissions"].median())
            elif n_21 == 1:
                forecast = float(df.loc[mask_21, "admissions"].values[0])

            # Step 2: If no rows within 21 days, expand to 28 days
            if forecast is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    candidates = df[mask_28].copy()
                    candidates["diff"] = (candidates["date"] - anchor).abs()
                    closest_idx = candidates["diff"].idxmin()
                    forecast = float(df.loc[closest_idx, "admissions"])

            # Step 3: Fallback - median admissions in target month of previous year
            if forecast is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    forecast = float(df.loc[mask_month, "admissions"].median())

            # Step 4: Fallback - median of all admissions
            if forecast is None:
                forecast = float(np.median(values))

            # Step 5: Fallback - 0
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