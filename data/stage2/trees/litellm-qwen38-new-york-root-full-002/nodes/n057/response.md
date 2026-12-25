

```python
"""
Blended short-lag with seasonal context; centered median seasonal analogue for long-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  1. damped = last + 0.5 * max(0, last - prev) (or just last if only 1 row)
  2. seasonal_anchor = target_end_date - 364 days
  3. Find nearest row within 14 days of seasonal_anchor. If found, seasonal = that row's value.
     If not found within 14 days, expand to 28 days. If still not found, seasonal = None.
  4. If seasonal is not None and seasonal > 0: forecast = 0.6*damped + 0.4*seasonal
     Otherwise: forecast = damped
- Long-lag (lag_days > 60): Centered median seasonal analogue (same as parent).
  anchor = target_end_date - 364 days. Find all rows within 21 days.
  If 2+ rows: median. If 1 row: that value. If 0 rows: expand to 28 days, closest row.
  Fallbacks: median in target month of prev year, median of all, 0.0.
- Empty history: 0.0. Clamp to nonnegative finite.

Control check:
- issue_date: 2024-11-13, target_end_date: 2024-11-23, target_lag_days: 14
- Last row: 2024-11-09 (55), prev: 2024-11-02 (15)
- lag_days = 14 <= 60, short-lag branch
- damped = 55 + 0.5*max(0, 55-15) = 55 + 20 = 75
- seasonal_anchor = 2024-11-23 - 364 = 2023-11-24
- Nearest row within 14 days: 2023-11-25 (178), diff = 1 day
- seasonal = 178 > 0
- forecast = 0.6*75 + 0.4*178 = 45 + 71.2 = 116.2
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
            # SHORT-LAG: damped trend blended with seasonal analogue
            # Step 1: damped trend
            if len(df) >= 2:
                prev_val = float(values[-2])
                damped = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                damped = last_val

            # Step 2: seasonal analogue
            seasonal_anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - seasonal_anchor).abs()

            seasonal = None

            # Try 14-day window first
            mask_14 = date_diff <= pd.Timedelta(days=14)
            if mask_14.any():
                # Find the nearest row within 14 days
                candidates = df[mask_14].copy()
                candidates["diff"] = (candidates["date"] - seasonal_anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                seasonal = float(df.loc[closest_idx, "admissions"])

            # If not found within 14 days, expand to 28 days
            if seasonal is None:
                mask_28 = date_diff <= pd.Timedelta(days=28)
                if mask_28.any():
                    candidates = df[mask_28].copy()
                    candidates["diff"] = (candidates["date"] - seasonal_anchor).abs()
                    closest_idx = candidates["diff"].idxmin()
                    seasonal = float(df.loc[closest_idx, "admissions"])

            # Step 3: blend
            if seasonal is not None and seasonal > 0:
                forecast = 0.6 * damped + 0.4 * seasonal
            else:
                forecast = damped

        else:
            # LONG-LAG: centered median seasonal analogue (unchanged from parent)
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