

```python
#!/usr/bin/env python3
"""
Damped OLS Trend for weekly California influenza hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, fit an OLS linear trend
on the last min(6, n) observations and extrapolate h = gap_days/7.0 weekly
steps ahead with damping factor phi=0.7:

    forecast = y_last + b * phi * (1 - phi^h) / (1 - phi)

The 6-week window is shorter than the parent's 12-week Holt window, making
the slope estimate more responsive to recent acceleration without the
variance introduced by Holt's recursive level-trend coupling. The lower
damping (0.7 vs 0.8) further reduces over-extrapolation on noisy
flu-season data.

For long gaps (>28 days) or n < 3: find the observation closest to
target_end_date - 364 days; if within 14 days use its value, else use
mean of last min(4, n) observations.

Fallback: if OLS produces non-finite or negative result, use mean of
last 4 observations.

The forecast is clipped to [0, inf).
"""

import json
import os
import numpy as np
import pandas as pd


def ols_damped_trend(y, h, phi=0.7):
    """OLS on last min(6, n) observations with damped trend extrapolation."""
    k = min(6, len(y))
    recent = y[-k:]
    x = np.arange(k, dtype=float)
    y_arr = recent.astype(float)
    x_mean = x.mean()
    y_mean = y_arr.mean()
    Sxx = np.sum((x - x_mean) ** 2)
    Sxy = np.sum((x - x_mean) * (y_arr - y_mean))
    if Sxx == 0:
        b = 0.0
    else:
        b = Sxy / Sxx
    y_last = y_arr[-1]
    if phi == 1.0:
        return y_last + b * h
    else:
        damped_sum = phi * (1.0 - phi**h) / (1.0 - phi)
        return y_last + b * damped_sum


def main():
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days
    n = len(df)
    y = df["admissions"].values.astype(float)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: OLS damped trend on last 6 weeks
        h = gap_days / 7.0
        forecast = ols_damped_trend(y, h, phi=0.7)

        # Fallback if OLS gives non-finite or negative
        if not np.isfinite(forecast) or forecast < 0:
            k = min(4, n)
            forecast = float(y[-k:].mean())
    else:
        # Fallback: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[idx])
        else:
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```