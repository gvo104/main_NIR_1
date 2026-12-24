

```python
#!/usr/bin/env python3
"""
Damped Linear Trend Extrapolation for weekly California influenza
hospital admissions.

Mechanism: When the gap between the last observation and target_end_date is
<= 28 days and at least 3 observations are available, fit an OLS linear
regression to the last min(6, n) weekly observations to obtain slope b.
Then apply a damped trend extrapolation using damping factor phi=0.7:

    forecast = y_last + b * phi * (1 - phi**h) / (1 - phi)

where h = gap_days / 7.0 is the number of weekly steps ahead from the last
observation, and y_last is the last observed admissions value.

The damping factor reduces over-extrapolation during volatile flu-season
weeks. The full trend (parent) overshoots because week-to-week noise
inflates the fitted slope; damping preserves directional signal while
limiting the extrapolation magnitude.

Fallback: When gap > 28 days or fewer than 3 observations, use an annual
analogue (observation closest to target_end_date - 364 days, within 14 days).
If no row is within 14 days of the analogue date, fall back to the mean of
the last 4 observations.

The forecast is clipped to be nonnegative and finite.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    history_path = "./input/history.csv"
    task_path = "./input/task.json"
    output_path = "./working/prediction.json"

    df = pd.read_csv(history_path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    with open(task_path, "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    # Ensure working directory exists
    os.makedirs("./working", exist_ok=True)

    last_date = df["date"].iloc[-1]
    gap_days = (target_end_date - last_date).days

    n = len(df)

    if gap_days <= 28 and n >= 3:
        # Main mechanism: damped linear trend on last min(6, n) observations
        k = min(6, n)
        recent = df.iloc[-k:]
        y = recent["admissions"].values.astype(float)
        x = np.arange(k, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        Sxx = np.sum((x - x_mean) ** 2)
        Sxy = np.sum((x - x_mean) * (y - y_mean))

        if Sxx == 0:
            b = 0.0
        else:
            b = Sxy / Sxx

        y_last = y[-1]
        h = gap_days / 7.0
        phi = 0.7

        if phi == 1.0:
            # Degenerate case: fall back to full trend
            forecast = y_last + b * h
        else:
            # Damped trend: sum of damped increments
            damped_sum = phi * (1.0 - phi ** h) / (1.0 - phi)
            forecast = y_last + b * damped_sum
    else:
        # Fallback: annual analogue
        target_minus_364 = target_end_date - pd.Timedelta(days=364)
        diffs = (df["date"] - target_minus_364).abs()
        idx = diffs.idxmin()
        min_diff = diffs.loc[idx]

        if min_diff <= pd.Timedelta(days=14):
            forecast = float(df["admissions"].iloc[idx])
        else:
            # No close annual analogue; use mean of last 4 weeks
            k = min(4, n)
            forecast = float(df["admissions"].iloc[-k:].mean())

    # Clip to nonnegative
    forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = 0.0

    # Write output
    prediction = {"prediction": float(forecast)}
    with open(output_path, "w") as f:
        json.dump(prediction, f)


if __name__ == "__main__":
    main()
```