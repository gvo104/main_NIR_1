

```python
"""
Peak-ratio scaled 364-day analogue for long-lag; 3-week damped trend for short-lag.

Mechanism:
- Short-lag (lag_days <= 60):
  - Find val_3_ago as the observation whose date is closest to (last_date - 21 days).
  - slope = (last_val - val_3_ago) / 3.0
  - prediction = last_val + 0.5 * max(0.0, slope)
  - Fallbacks: 2-row formula, single value, or 0.
- Long-lag (lag_days > 60):
  a. Find 364-day analogue: closest obs to (target_end_date - 364d) within 28 days.
     Fallbacks: median in target month of prev year, median of all, 0.
  b. Split data at midpoint: first_half = df[:len//2], second_half = df[len//2:].
  c. prev_peak = max(admissions in first_half). recent_peak = max(admissions in second_half).
  d. If len(df) >= 10 and prev_peak > 0:
     scale = recent_peak / prev_peak
     prediction = analogue_val * scale
  e. Else: prediction = analogue_val (unscaled).

Rationale: Flu season intensity varies year to year. Scaling the 364-day analogue by
the ratio of the most recent season's peak to the previous season's peak accounts for
this variation, reducing error on long-lag origins where the unscaled analogue may be
miscalibrated.

Control check (long-lag case):
- target_end_date=2024-11-16, last_date=2024-04-27, lag_days=203 > 60
- anchor = 2024-11-16 - 364d = 2023-11-18
- analogue_val = 123 (obs on 2023-11-18)
- len(df)=83, mid=41, first_half=df[:41], second_half=df[41:]
- prev_peak = max of first_half (2022-23 season peak)
- recent_peak = max of second_half = 411 (2024-04-06)
- scale = 411/prev_peak, prediction = 123 * (411/prev_peak) > 123 if 411 > prev_peak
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
                anchor = last_date - pd.Timedelta(days=21)
                date_diff = (dates - anchor).abs()
                closest_idx = date_diff.idxmin()
                val_3_ago = float(values[closest_idx])
                slope = (last_val - val_3_ago) / 3.0
                forecast = last_val + 0.5 * max(0.0, slope)
            elif len(df) >= 2:
                prev_val = float(values[-2])
                forecast = last_val + 0.5 * max(0.0, last_val - prev_val)
            else:
                forecast = last_val
        else:
            # LONG-LAG: 364-day analogue with peak-ratio scaling
            anchor = target_end_date - pd.Timedelta(days=364)
            date_diff = (dates - anchor).abs()

            analogue_val = None

            # Find closest row within 28 days of anchor
            mask = date_diff <= pd.Timedelta(days=28)
            if mask.any():
                candidates = df[mask].copy()
                candidates["diff"] = (candidates["date"] - anchor).abs()
                closest_idx = candidates["diff"].idxmin()
                analogue_val = float(df.loc[closest_idx, "admissions"])

            # Fallback: median admissions in target month of previous year
            if analogue_val is None:
                target_month = target_end_date.month
                prev_year = target_end_date.year - 1
                mask_month = (df["date"].dt.month == target_month) & (
                    df["date"].dt.year == prev_year
                )
                if mask_month.any():
                    analogue_val = float(df.loc[mask_month, "admissions"].median())

            # Fallback: median of all admissions
            if analogue_val is None:
                analogue_val = float(np.median(values))

            # Fallback: 0
            if analogue_val is None:
                analogue_val = 0.0

            # Peak-ratio scaling
            if len(df) >= 10:
                mid = len(df) // 2
                first_half = df[:mid]
                second_half = df[mid:]
                prev_peak = float(first_half["admissions"].max())
                recent_peak = float(second_half["admissions"].max())

                if prev_peak > 0:
                    scale = recent_peak / prev_peak
                    forecast = analogue_val * scale
                else:
                    forecast = analogue_val
            else:
                forecast = analogue_val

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