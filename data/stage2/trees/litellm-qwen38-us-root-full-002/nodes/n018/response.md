

```python
#!/usr/bin/env python3
"""
Multi-week annual analogue for long-lag origins in weekly US influenza hospital admissions.

Mechanism:
- Compute w = (target_end_date - last_obs_date).days / 7.0.
- If n >= 2 and w <= 4: fit OLS on last min(6, n) observations to get slope b.
  Compute damped_sum = phi * (1 - phi**w) / (1 - phi) with phi = 0.5.
  prediction = last_value + b * damped_sum, clipped to >= 0.
- If n >= 2 and w > 4: compute analogue_date = target_end_date - 364 days.
  Find the index of the row closest to analogue_date in the sorted history.
  Take that row plus up to one adjacent row before and one after (yielding 1-3 rows).
  prediction = mean of admissions in that window, clipped to >= 0.
- If n == 1: use that single value.
- If n == 0: prediction = 0.0.

Deviation from parent: The parent's long-lag branch selects exactly one row (closest to
target_end_date - 364 days). This implementation averages up to 3 adjacent weekly
observations around that analogue date to reduce variance, since adjacent weeks in the
same seasonal phase are highly correlated.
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

    n = len(df)
    last_obs_date = df["date"].iloc[-1]

    # Compute gap in weeks between last observation and target
    w = (target_end_date - last_obs_date).days / 7.0

    if n >= 2 and w <= 4:
        # Damped trend on last min(6, n) observations
        m = min(6, n)
        y = df["admissions"].iloc[-m:].values.astype(float)
        x = np.arange(m, dtype=float)

        # OLS: y = a + b*x
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        # ss_xx > 0 guaranteed since m >= 2 and x are distinct
        b = ss_xy / ss_xx

        # Damped sum: sum of phi^i for i=1..w (continuous approximation)
        phi = 0.5
        damped_sum = phi * (1.0 - phi**w) / (1.0 - phi)

        last_value = float(y[-1])
        prediction = last_value + b * damped_sum
        prediction = max(0.0, prediction)

    elif n >= 2 and w > 4:
        # Multi-week annual analogue: find row closest to target_end_date - 364 days
        analogue_date = target_end_date - pd.Timedelta(days=364)
        idx = (df["date"] - analogue_date).abs().idxmin()

        # Take the row at idx plus one before and one after (if they exist)
        lo = max(0, idx - 1)
        hi = min(n - 1, idx + 1)
        window = df["admissions"].iloc[lo:hi + 1].values.astype(float)
        prediction = float(np.mean(window))
        prediction = max(0.0, prediction)

    elif n == 1:
        # Naive fallback: single observation
        prediction = float(df["admissions"].iloc[0])

    else:
        # No data available
        prediction = 0.0

    # Write output
    os.makedirs("./working", exist_ok=True)
    with open("./working/prediction.json", "w") as f:
        json.dump({"prediction": prediction}, f)


if __name__ == "__main__":
    main()
```