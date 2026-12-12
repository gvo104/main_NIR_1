```python
#!/usr/bin/env python3
"""
Linear Trend Extrapolation (6-Week Window) for weekly California influenza hospital admissions.

Mechanism: Fits a linear OLS to the last 6 observations (or fewer if unavailable),
then extrapolates to the target date using the calendar gap in weeks.

Applicability: Best when the series is in a clear short-term trend (e.g., rising flu onset)
and the forecast horizon is short (1-2 weeks). For long lags (e.g., 200+ days), the
extrapolation degrades but clamping to 0 provides a safe fallback.

No material deviation from the planned mechanism.
"""

import json
import os
import numpy as np
import pandas as pd


def main():
    # Read inputs
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Take last N=6 rows (or all if fewer)
    N = 6
    if len(df) < N:
        N = len(df)

    recent = df.tail(N).reset_index(drop=True)
    y = recent["admissions"].values.astype(float)
    x = np.arange(N, dtype=float)

    last_obs_date = recent["date"].iloc[-1]

    # Fallback: if N < 2, use naive (last value)
    if N < 2:
        forecast = max(0.0, y[-1])
    else:
        # Fit OLS: y = a + b*x
        coeffs = np.polyfit(x, y, 1)
        b, a = coeffs[0], coeffs[1]

        # Compute target_week_index from calendar dates
        target_week_index = (target_end_date - last_obs_date).days / 7.0

        # x_target
        x_target = (N - 1) + target_week_index

        # Forecast
        forecast = a + b * x_target

        # Clamp to nonnegative
        forecast = max(0.0, forecast)

    # Ensure finite
    if not np.isfinite(forecast):
        forecast = max(0.0, y[-1])

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": float(forecast)}, f)


if __name__ == "__main__":
    main()
```