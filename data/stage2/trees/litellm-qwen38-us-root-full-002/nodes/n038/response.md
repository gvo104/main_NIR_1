

```python
#!/usr/bin/env python3
"""
Short-lag damped-trend/seasonal-ratio ensemble for weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4:
  1. Damped trend: OLS slope on last min(6, n) observations, phi=0.5,
     damped_sum = phi*(1-phi**w)/(1-phi), trend = max(0, last_value + slope*damped_sum).
  2. Seasonal ratio: ta = target_end_date - 364 days, cp = last_date - 364 days.
     Find closest rows to ta and cp. If both exist within 7 days and prior_value > 0,
     ratio = last_value/prior_value clipped to [0.25, 4],
     seasonal = max(0, target_value * ratio).
     prediction = 0.5*trend + 0.5*seasonal.
  3. If seasonal conditions not met, prediction = trend.
- If n >= 2 and w > 4: multi-week annual analogue (closest row to target_end_date - 364
  days plus one adjacent before and after, unweighted mean).
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The parent's short-lag branch uses only the damped trend.
This implementation adds a 50/50 ensemble with a previous-year seasonal target scaled
by the current/previous-year ratio when prior-year dates are available and the ratio
is not extreme, which should improve accuracy when seasonal patterns are present.
"""

import json
import os
import numpy as np
import pandas as pd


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

        # Seasonal ratio component
        ta = target_end_date - pd.Timedelta(days=364)
        cp = last_obs_date - pd.Timedelta(days=364)

        # Find closest row to ta (target's prior-year date)
        idx_ta = (df["date"] - ta).abs().idxmin()
        ta_date = df["date"].iloc[idx_ta]
        ta_value = float(df["admissions"].iloc[idx_ta])

        # Find closest row to cp (last obs's prior-year date)
        idx_cp = (df["date"] - cp).abs().idxmin()
        cp_date = df["date"].iloc[idx_cp]
        cp_value = float(df["admissions"].iloc[idx_cp])

        # Check both are within 7 days of their target dates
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