

```python
#!/usr/bin/env python3
"""
Holt's Double Exponential Smoothing for weekly US influenza hospital admissions.

Mechanism:
- Short-lag regime (gap_days <= 28): Apply Holt's method (alpha=0.3, beta=0.1)
  over the full history. Forecast = level_{n-1} + h * trend_{n-1} where
  h = round(gap_days / 7).
- Long-lag regime (gap_days > 28): Annual analogue (observation closest to
  target_end_date - 364 days, preserving day-of-week alignment).
- Fallback: n==0 -> 0, n==1 -> y_0, n==2 -> y_1 (last observation).

Applicability: Holt's method adaptively weights recent observations more heavily
than older ones via recursive exponential smoothing, producing a smoother and
more conservative trend estimate than fixed-window OLS. This avoids
over-extrapolation from transient slopes that a straight line fitted over 8
weeks might capture.

Deviation from parent: Replaces the 8-week OLS linear trend with Holt's
recursive exponential smoothing. The long-lag annual-analogue branch is
preserved unchanged from the parent.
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

    history = pd.read_csv("./input/history.csv", parse_dates=["date"])
    history = history.sort_values("date").reset_index(drop=True)

    n = len(history)

    if n == 0:
        prediction = 0.0
    elif n == 1:
        prediction = float(history["admissions"].iloc[0])
    elif n == 2:
        prediction = float(history["admissions"].iloc[1])
    else:
        last_obs_date = history["date"].iloc[-1]
        gap_days = (target_end_date - last_obs_date).days

        if gap_days > 28:
            # Long-lag: annual analogue fallback
            target_last_year = target_end_date - pd.Timedelta(days=364)
            diffs = (history["date"] - target_last_year).abs()
            idx = diffs.idxmin()
            prediction = float(history["admissions"].iloc[idx])
        else:
            # Short-lag: Holt's double exponential smoothing
            alpha = 0.3
            beta = 0.1

            y = history["admissions"].values.astype(float)

            # Initialize level and trend
            level = y[0]
            trend = y[1] - y[0]

            # Recursive update for t = 1, 2, ..., n-1
            for t in range(1, n):
                prev_level = level
                level = alpha * y[t] + (1.0 - alpha) * (prev_level + trend)
                trend = beta * (level - prev_level) + (1.0 - beta) * trend

            # Forecast horizon in weeks
            h = round(gap_days / 7.0)
            h = max(0, h)

            prediction = level + h * trend

    # Ensure finite and nonnegative
    if not np.isfinite(prediction) or prediction < 0:
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```