

```python
#!/usr/bin/env python3
"""
Short-lag damped-trend/seasonal-ratio ensemble with multi-week smoothed seasonal ratio.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4 (short-lag branch):
  1. Damped trend: OLS slope on last min(6, n) observations, phi=0.5,
     damped_sum = phi*(1-phi**w)/(1-phi), trend = max(0, last_value + slope*damped_sum).
  2. Seasonal ratio with 3-week smoothing:
     - ta = target_end_date - 364 days. Find closest row index idx_ta.
       ta_value = mean of admissions at [idx_ta-1, idx_ta, idx_ta+1] (clipped to valid range).
       If fewer than 2 valid indices, use single point.
     - cp = last_obs_date - 364 days. Find closest row index idx_cp.
       cp_value = mean of admissions at [idx_cp-1, idx_cp, idx_cp+1] (clipped to valid range).
       If fewer than 2 valid indices, use single point.
     - Proximity check uses center point's distance (must be <= 7 days).
     - ratio = last_value / cp_value, clipped to [0.25, 4.0].
     - seasonal = max(0, ta_value * ratio).
     - prediction = 0.5*trend + 0.5*seasonal.
  3. If seasonal conditions not met, prediction = trend.
- If n >= 2 and w > 4: multi-week annual analogue (closest row to target_end_date - 364
  days plus one adjacent before and after, unweighted mean).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The seasonal ratio computation now uses 3-week averages for both
ta_value and cp_value instead of single points, reducing week-to-week noise in the ratio.
The 7-day proximity check still uses the center (closest) point's distance.
"""

import json
import os
import numpy as np
import pandas as pd


def smoothed_value(df, idx):
    """Average admissions at [idx-1, idx, idx+1], clipped to valid range.
    If fewer than 2 valid indices, use single point."""
    n = len(df)
    lo = max(0, idx - 1)
    hi = min(n - 1, idx + 1)
    window = df["admissions"].iloc[lo:hi + 1].values.astype(float)
    if len(window) < 2:
        return float(window[0])
    return float(np.mean(window))


def main():
    with open("./input/task.json", "r") as f:
        task = json.load(f)

    target_end_date = pd.Timestamp(task["target_end_date"])

    df = pd.read_csv("./input/history.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        b = ss_xy / ss_xx

        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        trend = max(0.0, last_value + b * damped_sum)

        # Seasonal ratio component with 3-week smoothing
        ta = target_end_date - pd.Timedelta(days=364)
        cp = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to ta (target's prior-year date)
        idx_ta = (df["date"] - ta).abs().idxmin()
        ta_date = df["date"].iloc[idx_ta]
        ta_value = smoothed_value(df, idx_ta)

        # Find closest row to cp (last obs's prior-year date)
        idx_cp = (df["date"] - cp).abs().idxmin()
        cp_date = df["date"].iloc[idx_cp]
        cp_value = smoothed_value(df, idx_cp)

        # Check both are within 7 days of their target dates (center point distance)
        ta_diff = abs((ta_date - ta).days)
        cp_diff = abs((cp_date - cp).days)

        if ta_diff <= 7 and cp_diff <= 7 and cp_value > 0:
            ratio = last_value / cp_value
            ratio = max(0.25, min(4.0, ratio))
            seasonal = max(0.0, ta_value * ratio)
            prediction = 0.5 * trend + 0.5 * seasonal
        else:
            prediction = trend

    elif n >= 2 and w > 4:
        # Multi-week annual analogue: closest row to target_end_date - 364 days
        # plus one adjacent before and after
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)
        window = df["admissions"].iloc[lo:hi + 1].values.astype(float)
        prediction = float(np.mean(window))
        prediction = max(0.0, prediction)

    elif n == 1:
        prediction = float(df["admissions"].iloc[0])

    else:
        prediction = 0.0

    # Final safety: ensure finite and nonnegative
    if not np.isfinite(prediction):
        prediction = 0.0
    prediction = max(0.0, prediction)

    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```