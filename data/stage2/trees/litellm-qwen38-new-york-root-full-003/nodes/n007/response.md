

```python
#!/usr/bin/env python3
"""
Weighted Seasonal Blend forecasting for weekly NY influenza hospital admissions.

Mechanism:
- Compute gap_days between last observation and target_end_date.
- Find seasonal_analogue_target: the observation closest to (target_end_date - 364 days).
  If no observation is within 21 days of that date, set to None.
- Three branches based on gap_days:
  - Short lag (gap <= 21): 50/50 blend of last observation and seasonal analogue.
    If no analogue, fall back to last observation (parent logic).
  - Medium lag (22-60): 50/50 blend of mean of last 3 and seasonal analogue.
    If no analogue, fall back to mean of last 3 (parent logic).
  - Long lag (> 60): 70/30 blend favoring seasonal analogue over mean of last 3.
    If no analogue, fall back to closest observation to analogue date (parent logic).
- All forecasts clipped to nonnegative.

Rationale: Blending the recent level with the seasonal analogue hedges between
"the current epidemic level persists" and "last year's pattern repeats."
For long lags where the recent level is from a different season, a 70/30 weight
toward the seasonal analogue is more appropriate.
"""

import json
import os
import pandas as pd
import numpy as np


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    # Find seasonal analogue target
    analogue_date = target_end_date - pd.Timedelta(days=364)
    diffs = (df["date"] - analogue_date).abs()
    idx = diffs.idxmin()
    min_diff = diffs.loc[idx]  # Timedelta

    if min_diff <= pd.Timedelta(days=21):
        seasonal_analogue_target = float(df["admissions"].iloc[idx])
    else:
        seasonal_analogue_target = None

    # Branch based on gap_days
    if gap_days <= 21:
        last_obs = float(df["admissions"].iloc[-1])
        if seasonal_analogue_target is not None:
            forecast = 0.5 * last_obs + 0.5 * seasonal_analogue_target
        else:
            forecast = last_obs
    elif gap_days <= 60:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.5 * recent_mean + 0.5 * seasonal_analogue_target
        else:
            forecast = recent_mean
    else:
        n = min(3, len(df))
        recent_mean = float(df["admissions"].iloc[-n:].mean())
        if seasonal_analogue_target is not None:
            forecast = 0.7 * seasonal_analogue_target + 0.3 * recent_mean
        else:
            # Fallback: parent's original logic for long lag = closest observation to analogue date
            forecast = float(df["admissions"].iloc[idx])

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": forecast}, f)


if __name__ == "__main__":
    main()
```