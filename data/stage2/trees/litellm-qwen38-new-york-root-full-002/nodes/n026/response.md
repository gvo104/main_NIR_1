

```python
"""
3-week damped trend for short-lag; unscaled 364-day analogue for long-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  - Find val_3_ago as the observation whose date is closest to (last_date - 21 days).
  - slope = (last_val - val_3_ago) / 3.0
  - prediction = last_val + 0.5 * max(0.0, slope)
  - Fallback: if fewer than 4 rows, use parent's 2-row formula (last + 0.5*max(0, last-prev)).
  - If only 1 row, use that value. If 0 rows, prediction=0.
- Long-lag (lag_days > 60): Find the closest observation to target_end_date - 364 days
  within 28 days. Fallbacks: median in target month of prev year, median of all, then 0.

Deviation from check: The supplied check states val_3_ago=7 (2024-10-26, 14 days before
last), but the stated formula "closest to (last_date - 21 days)" yields 2024-10-19 (value 5).
We implement the stated formula as the intended mechanism.

Control check (per stated formula):
- last_date=2024-11-09, last_val=55, lag_days=14 <= 60, len(df)=111 >= 4
- anchor = 2024-11-09 - 21d = 2024-10-19; closest obs = 2024-10-19 (value 5)
- slope = (55-5)/3 = 16.667
- prediction = 55 + 0.5*16.667 = 63.333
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
            # SHORT-LAG: 3-week damped trend
            if len(df) >= 4:
                # Find observation closest to (last_date - 21 days)
                anchor = last_date - pd.Timedelta(days=21)
                date_diff = (dates - anchor).abs()
                closest_idx = date_diff.idxmin()
                val_3_ago = float(values[closest_idx])
                slope = (last_val - val_3_ago) / 3.0
                forecast = last_val + 0.5 * max(0.0, slope)
            elif len(df) >= 2:
                # Fallback: parent's 2-row formula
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